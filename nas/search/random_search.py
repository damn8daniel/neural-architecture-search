"""Random search baseline.

Samples architectures uniformly at random and evaluates them, keeping
track of the best one found.  Serves as a surprisingly strong baseline
against which more sophisticated strategies should be compared.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Callable

import torch

from nas.search.base import BaseSearcher, SearchResult
from nas.spaces.macro import MacroGenotype, MacroSearchSpace, random_macro_genotype

logger = logging.getLogger(__name__)


class RandomSearcher(BaseSearcher):
    """Uniform random architecture search."""

    def __init__(
        self,
        num_samples: int = 200,
        fitness_fn: Callable[[MacroGenotype], float] | None = None,
        num_classes: int = 10,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ):
        super().__init__(device)
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.rng = random.Random(seed)
        self._fitness_fn = fitness_fn or self._default_fitness

    def search(self, **kwargs: Any) -> SearchResult:
        self._start_timer()

        best_geno: MacroGenotype | None = None
        best_fitness = -float("inf")

        for i in range(self.num_samples):
            geno = random_macro_genotype(self.rng)
            fitness = self._fitness_fn(geno)

            if fitness > best_fitness:
                best_fitness = fitness
                best_geno = geno

            self._log_step(i, fitness=fitness, best_fitness=best_fitness)

            if (i + 1) % 20 == 0:
                logger.info(
                    f"Sample {i+1:4d}/{self.num_samples} | "
                    f"current={fitness:.4f} best={best_fitness:.4f}"
                )

        return SearchResult(
            architecture=best_geno,
            validation_accuracy=best_fitness,
            search_time_seconds=self._elapsed(),
            history=self.history,
            metadata={"strategy": "random", "num_samples": self.num_samples},
        )

    def _default_fitness(self, genotype: MacroGenotype) -> float:
        """SynFlow zero-cost proxy (same as evolutionary default)."""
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
