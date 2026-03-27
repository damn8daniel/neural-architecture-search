"""Zero-cost performance proxies.

These metrics estimate architecture quality *without any training*, using
only a single forward/backward pass on a mini-batch. They are orders of
magnitude cheaper than training and correlate surprisingly well with final
accuracy.

Implemented proxies:
- **SynFlow** (Tanaka et al., 2020): product of absolute parameter magnitudes
  along the path from input to output.
- **NASWOT** (Mellor et al., 2021): measures the diversity of activated
  ReLU patterns — higher diversity = better architecture.
- **Jacob_cov** (Mellor et al., 2021): log-determinant of the Jacobian
  covariance matrix at the output layer.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SynFlow
# ---------------------------------------------------------------------------

def synflow(model: nn.Module, device: torch.device | str = "cpu",
            input_size: tuple[int, ...] = (1, 3, 32, 32)) -> float:
    """Compute the SynFlow score.

    SynFlow = sum over all parameters of |theta| * |d R / d theta|
    where R is the product of all linear mappings (the "synaptic flow").

    Steps:
        1. Replace all parameters with their absolute values.
        2. Forward pass with all-ones input.
        3. Backward pass from the sum of outputs.
        4. Score = sum of |param * grad| for all parameters.
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    # Save originals and set params to absolute values
    signs: list[torch.Tensor] = []
    for p in model.parameters():
        signs.append(p.data.sign())
        p.data = p.data.abs()

    # All-ones input
    x = torch.ones(*input_size, device=device)
    logits = model(x)
    loss = logits.sum()
    loss.backward()

    score = 0.0
    for p in model.parameters():
        if p.grad is not None:
            score += (p.data * p.grad.data).abs().sum().item()

    # Restore signs
    for p, s in zip(model.parameters(), signs):
        p.data = p.data * s

    model.zero_grad()
    return score


# ---------------------------------------------------------------------------
# NASWOT (Neural Architecture Search Without Training)
# ---------------------------------------------------------------------------

def naswot(model: nn.Module, data_batch: torch.Tensor,
           device: torch.device | str = "cpu") -> float:
    """Compute the NASWOT score (ReLU activation pattern diversity).

    For each sample in the batch, record the binary activation pattern
    (which ReLU units fire). The score is the log-determinant of the
    kernel matrix K, where K[i,j] = hamming_similarity(pattern_i, pattern_j).
    Higher score = more diverse activation patterns = better architecture.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    data_batch = data_batch.to(device)

    # Register hooks on all ReLU layers to capture activation patterns
    activations: dict[int, list[torch.Tensor]] = {}
    hooks = []

    def _make_hook(layer_id: int):
        def hook_fn(module: nn.Module, inp: Any, out: torch.Tensor) -> None:
            activations.setdefault(layer_id, []).append((out > 0).float().detach())
        return hook_fn

    layer_id = 0
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            hooks.append(module.register_forward_hook(_make_hook(layer_id)))
            layer_id += 1

    if layer_id == 0:
        # No ReLU layers found; return 0
        return 0.0

    with torch.no_grad():
        model(data_batch)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Build binary activation vectors per sample
    batch_size = data_batch.size(0)
    patterns: list[np.ndarray] = []
    for b in range(batch_size):
        bits = []
        for lid in sorted(activations.keys()):
            act = activations[lid][0][b]  # shape: [C, H, W] or [D]
            bits.append(act.flatten().cpu().numpy())
        patterns.append(np.concatenate(bits))

    patterns_np = np.stack(patterns)  # (B, D)

    # Compute Hamming similarity kernel matrix
    # K[i,j] = fraction of positions where pattern_i == pattern_j
    K = np.zeros((batch_size, batch_size))
    for i in range(batch_size):
        for j in range(i, batch_size):
            sim = np.mean(patterns_np[i] == patterns_np[j])
            K[i, j] = sim
            K[j, i] = sim

    # Score = log |K|
    eigvals = np.linalg.eigvalsh(K)
    eigvals = np.maximum(eigvals, 1e-10)
    score = float(np.sum(np.log(eigvals)))
    return score


# ---------------------------------------------------------------------------
# Jacob_cov (Jacobian covariance)
# ---------------------------------------------------------------------------

def jacob_cov(model: nn.Module, data_batch: torch.Tensor,
              device: torch.device | str = "cpu",
              num_classes: int = 10) -> float:
    """Compute the Jacobian covariance score.

    Compute the Jacobian of the network output w.r.t. the input for each
    sample. Then compute the covariance matrix of the Jacobians across
    the batch. The score is the log-determinant of this covariance matrix.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    data_batch = data_batch.to(device).requires_grad_(True)

    batch_size = data_batch.size(0)
    logits = model(data_batch)

    # Compute Jacobian for each class output
    jacobians = []
    for c in range(min(num_classes, logits.size(1))):
        model.zero_grad()
        if data_batch.grad is not None:
            data_batch.grad.zero_()
        logits[:, c].sum().backward(retain_graph=True)
        jacobians.append(data_batch.grad.data.clone().view(batch_size, -1))

    # Stack: (num_classes, batch_size, input_dim) -> (batch_size, num_classes * input_dim)
    J = torch.cat(jacobians, dim=1).cpu().numpy()  # (B, C*D)

    # Covariance matrix across the batch
    J_centered = J - J.mean(axis=0, keepdims=True)
    cov = (J_centered.T @ J_centered) / max(batch_size - 1, 1)

    # Score = log |cov + eps*I|  (regularize for numerical stability)
    cov += 1e-5 * np.eye(cov.shape[0])
    sign, logdet = np.linalg.slogdet(cov)
    score = float(logdet) if sign > 0 else 0.0
    return score


# ---------------------------------------------------------------------------
# Unified interface
# ---------------------------------------------------------------------------

PROXY_REGISTRY: dict[str, Any] = {
    "synflow": synflow,
    "naswot": naswot,
    "jacob_cov": jacob_cov,
}


class ZeroCostPredictor:
    """Evaluate an architecture using one or more zero-cost proxies."""

    def __init__(self, proxies: list[str] | None = None,
                 device: torch.device | str = "cpu"):
        self.proxy_names = proxies or ["synflow", "naswot", "jacob_cov"]
        self.device = torch.device(device)

    def evaluate(self, model: nn.Module,
                 data_batch: torch.Tensor | None = None,
                 num_classes: int = 10) -> dict[str, float]:
        """Compute all configured zero-cost proxy scores."""
        results: dict[str, float] = {}
        for name in self.proxy_names:
            fn = PROXY_REGISTRY[name]
            try:
                if name == "synflow":
                    results[name] = fn(model, self.device)
                elif name == "naswot":
                    batch = data_batch if data_batch is not None else torch.randn(32, 3, 32, 32)
                    results[name] = fn(model, batch, self.device)
                elif name == "jacob_cov":
                    batch = data_batch if data_batch is not None else torch.randn(16, 3, 32, 32)
                    results[name] = fn(model, batch, self.device, num_classes)
                else:
                    results[name] = 0.0
            except Exception as e:
                logger.warning(f"Zero-cost proxy '{name}' failed: {e}")
                results[name] = 0.0
        return results
