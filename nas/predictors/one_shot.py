"""One-shot evaluation with weight sharing.

Train the supernet once, then evaluate candidate architectures by selecting
the corresponding sub-network and measuring its validation accuracy — the
shared weights serve as a (noisy) proxy for standalone training.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nas.spaces.supernet import SuperNet

logger = logging.getLogger(__name__)


class OneShotEvaluator:
    """Train a supernet and evaluate sub-architectures via weight sharing."""

    def __init__(
        self,
        supernet: SuperNet | None = None,
        num_classes: int = 10,
        num_cells: int = 8,
        num_nodes: int = 4,
        init_channels: int = 16,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.supernet = supernet or SuperNet(
            num_classes=num_classes, num_cells=num_cells,
            num_nodes=num_nodes, init_channels=init_channels,
        )
        self.supernet = self.supernet.to(self.device)

    def train_supernet(
        self,
        train_loader: DataLoader,
        epochs: int = 10,
        lr: float = 0.025,
        momentum: float = 0.9,
        weight_decay: float = 3e-4,
    ) -> list[float]:
        """Train the supernet with uniform path sampling (single-path one-shot).

        At each step, sample a random sub-architecture and only update its weights.
        Returns the list of training losses per epoch.
        """
        optimizer = torch.optim.SGD(
            self.supernet.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        rng = random.Random(42)

        losses: list[float] = []
        self.supernet.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            count = 0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                arch = self.supernet.sample_architecture(rng)
                logits = self.supernet(x, arch)
                loss = F.cross_entropy(logits, y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.supernet.parameters(), 5.0)
                optimizer.step()
                epoch_loss += loss.item() * x.size(0)
                count += x.size(0)

            scheduler.step()
            avg_loss = epoch_loss / max(count, 1)
            losses.append(avg_loss)
            logger.info(f"SuperNet epoch {epoch:3d} | loss={avg_loss:.4f}")

        return losses

    @torch.no_grad()
    def evaluate_architecture(
        self,
        arch: dict[str, Any],
        val_loader: DataLoader,
    ) -> float:
        """Evaluate a specific sub-architecture on the validation set.

        Returns top-1 accuracy.
        """
        self.supernet.eval()
        correct = 0
        total = 0
        for x, y in val_loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.supernet(x, arch)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        return correct / max(total, 1)

    def rank_architectures(
        self,
        architectures: list[dict[str, Any]],
        val_loader: DataLoader,
    ) -> list[tuple[int, float]]:
        """Rank architectures by their one-shot validation accuracy.

        Returns list of (index, accuracy) sorted descending.
        """
        results: list[tuple[int, float]] = []
        for idx, arch in enumerate(architectures):
            acc = self.evaluate_architecture(arch, val_loader)
            results.append((idx, acc))
        results.sort(key=lambda t: t[1], reverse=True)
        return results
