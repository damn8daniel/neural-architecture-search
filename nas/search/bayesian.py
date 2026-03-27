"""Bayesian Optimization for NAS with Gaussian Process surrogate.

Architecture encodings are mapped to a fixed-length feature vector, then
modeled with a GP. We implement the GP from scratch using NumPy/SciPy
(no external BO library), including:
- RBF and Matern-5/2 kernels
- Cholesky-based posterior inference
- Expected Improvement (EI), Upper Confidence Bound (UCB), and
  Probability of Improvement (PI) acquisition functions
"""

from __future__ import annotations

import logging
import random
from typing import Any, Callable

import numpy as np
from scipy.linalg import cho_solve, cho_factor
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import norm

import torch

from nas.search.base import BaseSearcher, SearchResult
from nas.spaces.macro import (
    MacroGenotype, MacroSearchSpace,
    random_macro_genotype, CHANNEL_OPTIONS, BLOCK_TYPES, MAX_LAYERS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Kernel functions
# ---------------------------------------------------------------------------

def rbf_kernel(X1: np.ndarray, X2: np.ndarray,
               length_scale: float = 1.0, variance: float = 1.0) -> np.ndarray:
    """Radial Basis Function (squared exponential) kernel."""
    sq_dist = np.sum(X1**2, axis=1, keepdims=True) + \
              np.sum(X2**2, axis=1) - 2.0 * X1 @ X2.T
    return variance * np.exp(-0.5 * sq_dist / length_scale**2)


def matern52_kernel(X1: np.ndarray, X2: np.ndarray,
                    length_scale: float = 1.0, variance: float = 1.0) -> np.ndarray:
    """Matern-5/2 kernel."""
    sq_dist = np.sum(X1**2, axis=1, keepdims=True) + \
              np.sum(X2**2, axis=1) - 2.0 * X1 @ X2.T
    sq_dist = np.maximum(sq_dist, 1e-12)
    r = np.sqrt(sq_dist) / length_scale
    sqrt5r = np.sqrt(5.0) * r
    return variance * (1.0 + sqrt5r + 5.0 / 3.0 * r**2) * np.exp(-sqrt5r)


KERNELS = {"rbf": rbf_kernel, "matern": matern52_kernel}


# ---------------------------------------------------------------------------
# Gaussian Process
# ---------------------------------------------------------------------------

class GaussianProcess:
    """Minimal GP regression with Cholesky-based inference."""

    def __init__(self, kernel: str = "rbf", noise: float = 1e-4):
        self.kernel_fn = KERNELS[kernel]
        self.noise = noise
        self.length_scale = 1.0
        self.variance = 1.0
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self._L: np.ndarray | None = None
        self._alpha: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit GP to training data."""
        self.X_train = X
        self.y_train = y

        # Optimize hyperparameters via marginal likelihood
        self._optimize_hyperparams(X, y)

        K = self.kernel_fn(X, X, self.length_scale, self.variance)
        K += self.noise * np.eye(len(X))
        self._L = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._L, y)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict mean and standard deviation at test points."""
        assert self.X_train is not None
        K_star = self.kernel_fn(X, self.X_train, self.length_scale, self.variance)
        mu = K_star @ self._alpha

        v = cho_solve(self._L, K_star.T)
        K_ss = self.kernel_fn(X, X, self.length_scale, self.variance)
        cov = K_ss - K_star @ v
        std = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        return mu, std

    def _optimize_hyperparams(self, X: np.ndarray, y: np.ndarray) -> None:
        """Optimize length_scale and variance by maximizing log marginal likelihood."""
        def neg_log_marginal(theta: np.ndarray) -> float:
            ls, var = np.exp(theta[0]), np.exp(theta[1])
            K = self.kernel_fn(X, X, ls, var) + self.noise * np.eye(len(X))
            try:
                L = np.linalg.cholesky(K)
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
                nll = 0.5 * y @ alpha + np.sum(np.log(np.diag(L))) + 0.5 * len(X) * np.log(2 * np.pi)
                return float(nll)
            except np.linalg.LinAlgError:
                return 1e10

        result = scipy_minimize(
            neg_log_marginal,
            x0=np.array([0.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(-3, 3), (-3, 3)],
        )
        self.length_scale = np.exp(result.x[0])
        self.variance = np.exp(result.x[1])


# ---------------------------------------------------------------------------
# Acquisition functions
# ---------------------------------------------------------------------------

def expected_improvement(mu: np.ndarray, std: np.ndarray,
                         best_y: float, xi: float = 0.01) -> np.ndarray:
    """Expected Improvement acquisition function."""
    imp = mu - best_y - xi
    Z = imp / (std + 1e-10)
    ei = imp * norm.cdf(Z) + std * norm.pdf(Z)
    ei[std < 1e-10] = 0.0
    return ei


def upper_confidence_bound(mu: np.ndarray, std: np.ndarray,
                           kappa: float = 2.576, **_: Any) -> np.ndarray:
    """Upper Confidence Bound acquisition function."""
    return mu + kappa * std


def probability_of_improvement(mu: np.ndarray, std: np.ndarray,
                                best_y: float, xi: float = 0.01) -> np.ndarray:
    """Probability of Improvement acquisition function."""
    Z = (mu - best_y - xi) / (std + 1e-10)
    return norm.cdf(Z)


ACQUISITIONS: dict[str, Callable] = {
    "ei": expected_improvement,
    "ucb": upper_confidence_bound,
    "pi": probability_of_improvement,
}


# ---------------------------------------------------------------------------
# Architecture encoding
# ---------------------------------------------------------------------------

def encode_genotype(geno: MacroGenotype) -> np.ndarray:
    """Encode a MacroGenotype into a fixed-length numeric vector.

    Encoding: [num_layers_norm, channel_stats(4), block_type_counts(3),
               downsample_count, mean_channel_norm]
    """
    n = geno.num_layers / MAX_LAYERS
    ch = np.array(geno.channels, dtype=np.float64)
    ch_norm = ch / 256.0  # normalize by max possible
    ch_stats = [ch_norm.mean(), ch_norm.std(), ch_norm.min(), ch_norm.max()]
    bt_counts = [geno.block_types.count(i) / max(geno.num_layers, 1) for i in range(3)]
    ds_count = sum(geno.downsample_positions) / max(geno.num_layers, 1)
    return np.array([n] + ch_stats + bt_counts + [ds_count], dtype=np.float64)


# ---------------------------------------------------------------------------
# Bayesian searcher
# ---------------------------------------------------------------------------

class BayesianSearcher(BaseSearcher):
    """Bayesian optimization NAS with GP surrogate and acquisition function."""

    def __init__(
        self,
        num_iterations: int = 100,
        initial_random: int = 20,
        acquisition: str = "ei",
        kernel: str = "rbf",
        ucb_kappa: float = 2.576,
        xi: float = 0.01,
        fitness_fn: Callable[[MacroGenotype], float] | None = None,
        num_classes: int = 10,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ):
        super().__init__(device)
        self.num_iterations = num_iterations
        self.initial_random = initial_random
        self.acquisition_name = acquisition
        self.acquisition_fn = ACQUISITIONS[acquisition]
        self.ucb_kappa = ucb_kappa
        self.xi = xi
        self.num_classes = num_classes
        self.rng = random.Random(seed)
        self.gp = GaussianProcess(kernel=kernel)
        self._fitness_fn = fitness_fn or self._default_fitness

    def search(self, **kwargs: Any) -> SearchResult:
        self._start_timer()

        # Phase 1: random initialization
        genotypes: list[MacroGenotype] = []
        X_list: list[np.ndarray] = []
        y_list: list[float] = []

        for i in range(self.initial_random):
            geno = random_macro_genotype(self.rng)
            fitness = self._fitness_fn(geno)
            genotypes.append(geno)
            X_list.append(encode_genotype(geno))
            y_list.append(fitness)
            self._log_step(i, fitness=fitness, phase="random")
            logger.info(f"Init {i+1}/{self.initial_random} | fitness={fitness:.4f}")

        # Phase 2: Bayesian optimization loop
        for i in range(self.initial_random, self.num_iterations):
            X = np.stack(X_list)
            y = np.array(y_list)
            self.gp.fit(X, y)

            # Generate candidate architectures
            candidates = [random_macro_genotype(self.rng) for _ in range(200)]
            X_cand = np.stack([encode_genotype(g) for g in candidates])
            mu, std = self.gp.predict(X_cand)

            # Select best candidate according to acquisition function
            acq_kwargs: dict[str, Any] = {"best_y": y.max(), "xi": self.xi}
            if self.acquisition_name == "ucb":
                acq_kwargs["kappa"] = self.ucb_kappa
            acq_values = self.acquisition_fn(mu, std, **acq_kwargs)
            best_idx = int(np.argmax(acq_values))

            geno = candidates[best_idx]
            fitness = self._fitness_fn(geno)

            genotypes.append(geno)
            X_list.append(encode_genotype(geno))
            y_list.append(fitness)

            self._log_step(
                i, fitness=fitness, best_fitness=max(y_list),
                predicted_mu=float(mu[best_idx]),
                predicted_std=float(std[best_idx]),
                phase="bayesian",
            )
            if (i + 1) % 10 == 0:
                logger.info(
                    f"BO iter {i+1}/{self.num_iterations} | "
                    f"fitness={fitness:.4f} best={max(y_list):.4f}"
                )

        best_idx_overall = int(np.argmax(y_list))
        return SearchResult(
            architecture=genotypes[best_idx_overall],
            validation_accuracy=y_list[best_idx_overall],
            search_time_seconds=self._elapsed(),
            history=self.history,
            metadata={
                "strategy": "bayesian",
                "kernel": self.gp.kernel_fn.__name__,
                "acquisition": self.acquisition_name,
                "gp_length_scale": self.gp.length_scale,
                "gp_variance": self.gp.variance,
            },
        )

    def _default_fitness(self, genotype: MacroGenotype) -> float:
        """SynFlow zero-cost proxy."""
        try:
            model = MacroSearchSpace(genotype, num_classes=self.num_classes).to(self.device)
            model.eval()
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.abs()
            x = torch.ones(1, 3, 32, 32, device=self.device)
            loss = model(x).sum()
            loss.backward()
            score = sum(
                (p.data * p.grad.data).abs().sum().item()
                for p in model.parameters() if p.grad is not None
            )
            num_params = sum(p.numel() for p in model.parameters())
            del model
            return score / max(num_params, 1)
        except Exception:
            return 0.0
