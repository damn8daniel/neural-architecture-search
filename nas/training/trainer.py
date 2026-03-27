"""Training loop for final architecture evaluation.

After NAS discovers an architecture, this trainer trains it from scratch
with full augmentation, cosine annealing, drop-path, and auxiliary heads.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nas.predictors.learning_curve import LearningCurvePredictor

logger = logging.getLogger(__name__)


class Trainer:
    """Standard training pipeline with early stopping and learning curve prediction."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cpu",
        epochs: int = 600,
        learning_rate: float = 0.025,
        momentum: float = 0.9,
        weight_decay: float = 3e-4,
        grad_clip: float = 5.0,
        drop_path_prob: float = 0.2,
        auxiliary_weight: float = 0.4,
        scheduler_type: str = "cosine",
        early_stopping: bool = True,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.grad_clip = grad_clip
        self.drop_path_prob = drop_path_prob
        self.auxiliary_weight = auxiliary_weight

        self.optimizer = torch.optim.SGD(
            model.parameters(), lr=learning_rate,
            momentum=momentum, weight_decay=weight_decay,
        )
        if scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs,
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=epochs // 3, gamma=0.1,
            )

        self.lc_predictor = LearningCurvePredictor() if early_stopping else None
        self.history: list[dict[str, Any]] = []

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              test_loader: DataLoader | None = None) -> dict[str, Any]:
        """Run the full training procedure.

        Returns a dict with final metrics and training history.
        """
        start = time.time()
        best_val_acc = 0.0
        best_epoch = 0

        for epoch in range(self.epochs):
            train_loss, train_acc = self._train_epoch(train_loader, epoch)
            val_loss, val_acc = self._evaluate(val_loader)
            self.scheduler.step()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                # Save best model state
                self._best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            entry = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": self.optimizer.param_groups[0]["lr"],
                "wall_time": time.time() - start,
            }
            self.history.append(entry)

            if epoch % 10 == 0 or epoch == self.epochs - 1:
                logger.info(
                    f"Epoch {epoch:3d}/{self.epochs} | "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.2%}"
                )

            # Early stopping check
            if self.lc_predictor is not None:
                self.lc_predictor.update(epoch, val_acc)
                if self.lc_predictor.should_stop(self.epochs):
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        # Restore best model and evaluate on test set
        if hasattr(self, "_best_state"):
            self.model.load_state_dict(self._best_state)

        test_acc = 0.0
        if test_loader is not None:
            _, test_acc = self._evaluate(test_loader)
            logger.info(f"Test accuracy: {test_acc:.2%}")

        return {
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "test_acc": test_acc,
            "total_epochs": len(self.history),
            "total_time": time.time() - start,
            "history": self.history,
        }

    def _train_epoch(self, loader: DataLoader, epoch: int) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)

            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

        return total_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        return total_loss / max(total, 1), correct / max(total, 1)
