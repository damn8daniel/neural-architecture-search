"""DARTS — Differentiable Architecture Search.

Implements bilevel optimization:
    - **Inner loop**: update network weights w on training data
    - **Outer loop**: update architecture parameters alpha on validation data

Supports both first-order (faster) and second-order (unrolled) approximation
of the architecture gradient.

Reference: Liu et al., "DARTS: Differentiable Architecture Search", ICLR 2019.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nas.search.base import BaseSearcher, SearchResult
from nas.spaces.cell import CellSearchSpace

logger = logging.getLogger(__name__)


class _ArchitectOptimizer:
    """Handles the bilevel architecture parameter update."""

    def __init__(self, model: CellSearchSpace, lr: float, weight_decay: float,
                 unrolled: bool = False):
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.unrolled = unrolled
        self.optimizer = torch.optim.Adam(
            model.arch_parameters(), lr=lr, betas=(0.5, 0.999),
            weight_decay=weight_decay,
        )

    def step(self, train_batch: tuple[torch.Tensor, torch.Tensor],
             val_batch: tuple[torch.Tensor, torch.Tensor],
             w_optimizer: torch.optim.Optimizer,
             xi: float = 0.01) -> float:
        """One step of architecture parameter update.

        Returns the validation loss (float).
        """
        self.optimizer.zero_grad()

        if self.unrolled:
            self._backward_unrolled(train_batch, val_batch, w_optimizer, xi)
        else:
            self._backward_first_order(val_batch)

        self.optimizer.step()
        # Return val loss for logging
        with torch.no_grad():
            x_val, y_val = val_batch
            logits = self.model(x_val)
            val_loss = F.cross_entropy(logits, y_val).item()
        return val_loss

    def _backward_first_order(self, val_batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        """First-order approximation: just differentiate val loss w.r.t. alpha."""
        x_val, y_val = val_batch
        logits = self.model(x_val)
        loss = F.cross_entropy(logits, y_val)
        loss.backward()

    def _backward_unrolled(self, train_batch: tuple[torch.Tensor, torch.Tensor],
                           val_batch: tuple[torch.Tensor, torch.Tensor],
                           w_optimizer: torch.optim.Optimizer,
                           xi: float) -> None:
        """Second-order approximation via finite differences.

        Compute:  d L_val / d alpha - xi * d^2 L_train / (d alpha d w) * d L_train / d w

        We approximate the Hessian-vector product using finite differences:
            [d L_val(w+) / d alpha - d L_val(w-) / d alpha] / (2 * epsilon)
        where w+ = w + epsilon * d L_val / d w, w- = w - epsilon * d L_val / d w.
        """
        x_train, y_train = train_batch
        x_val, y_val = val_batch

        # Unrolled step: w' = w - xi * grad_w(L_train)
        model_copy = copy.deepcopy(self.model)
        logits_train = model_copy(x_train)
        loss_train = F.cross_entropy(logits_train, y_train)
        grads_w = torch.autograd.grad(loss_train, model_copy.weight_parameters())

        with torch.no_grad():
            for p, g in zip(model_copy.weight_parameters(), grads_w):
                p.sub_(xi * g)

        # Compute d L_val(w') / d alpha
        logits_val = model_copy(x_val)
        loss_val = F.cross_entropy(logits_val, y_val)
        grads_alpha = torch.autograd.grad(loss_val, model_copy.arch_parameters())

        # Finite-difference approximation for the Hessian-vector product
        epsilon = 0.01 / torch.cat([g.view(-1) for g in grads_w]).norm()

        # w+ = w + epsilon * grad_w(L_val(w'))
        dalpha_plus = self._compute_dalpha_fd(x_train, y_train, x_val, y_val,
                                              grads_w, +epsilon)
        dalpha_minus = self._compute_dalpha_fd(x_train, y_train, x_val, y_val,
                                               grads_w, -epsilon)

        # Approximate Hessian correction
        for a, da, dp, dm in zip(self.model.arch_parameters(), grads_alpha,
                                  dalpha_plus, dalpha_minus):
            hessian_correction = (dp - dm) / (2.0 * epsilon)
            a.grad = da - xi * hessian_correction

    def _compute_dalpha_fd(
        self, x_train: torch.Tensor, y_train: torch.Tensor,
        x_val: torch.Tensor, y_val: torch.Tensor,
        grads_w: tuple, epsilon: float,
    ) -> list[torch.Tensor]:
        """Perturb weights and compute d L_val / d alpha."""
        model_fd = copy.deepcopy(self.model)
        with torch.no_grad():
            for p, g in zip(model_fd.weight_parameters(), grads_w):
                p.add_(epsilon * g)
        logits = model_fd(x_val)
        loss = F.cross_entropy(logits, y_val)
        return list(torch.autograd.grad(loss, model_fd.arch_parameters()))


class DARTSSearcher(BaseSearcher):
    """Complete DARTS search procedure with bilevel optimization."""

    def __init__(
        self,
        C_in: int = 3,
        num_classes: int = 10,
        num_cells: int = 8,
        num_nodes: int = 4,
        init_channels: int = 16,
        search_epochs: int = 50,
        arch_lr: float = 3e-4,
        arch_wd: float = 1e-3,
        weight_lr: float = 0.025,
        weight_momentum: float = 0.9,
        weight_wd: float = 3e-4,
        grad_clip: float = 5.0,
        unrolled: bool = False,
        device: torch.device | str = "cpu",
    ):
        super().__init__(device)
        self.search_epochs = search_epochs
        self.grad_clip = grad_clip

        self.model = CellSearchSpace(
            C_in=C_in, num_classes=num_classes, num_cells=num_cells,
            num_nodes=num_nodes, init_channels=init_channels,
        ).to(self.device)

        self.w_optimizer = torch.optim.SGD(
            self.model.weight_parameters(), lr=weight_lr,
            momentum=weight_momentum, weight_decay=weight_wd,
        )
        self.w_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.w_optimizer, T_max=search_epochs,
        )

        self.arch_optimizer = _ArchitectOptimizer(
            self.model, lr=arch_lr, weight_decay=arch_wd, unrolled=unrolled,
        )

    def search(
        self,
        train_loader: DataLoader | None = None,
        val_loader: DataLoader | None = None,
        **kwargs: Any,
    ) -> SearchResult:
        """Run bilevel DARTS search.

        If loaders are not provided, creates synthetic data for demonstration.
        """
        self._start_timer()
        self.model.train()

        if train_loader is None or val_loader is None:
            train_loader, val_loader = self._make_synthetic_loaders()

        best_acc = 0.0
        for epoch in range(self.search_epochs):
            train_loss, train_acc = self._train_epoch(train_loader, val_loader)
            val_loss, val_acc = self._validate(val_loader)

            self.w_scheduler.step()

            if val_acc > best_acc:
                best_acc = val_acc

            self._log_step(
                epoch, train_loss=train_loss, train_acc=train_acc,
                val_loss=val_loss, val_acc=val_acc,
            )
            logger.info(
                f"Epoch {epoch:3d} | train_loss={train_loss:.4f} train_acc={train_acc:.2%} "
                f"| val_loss={val_loss:.4f} val_acc={val_acc:.2%}"
            )

        genotype = self.model.genotype()
        logger.info(f"Discovered genotype: {genotype}")

        return SearchResult(
            architecture=genotype,
            validation_accuracy=best_acc,
            search_time_seconds=self._elapsed(),
            history=self.history,
            metadata={"strategy": "darts", "epochs": self.search_epochs},
        )

    def _train_epoch(self, train_loader: DataLoader,
                     val_loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        val_iter = iter(val_loader)

        for x_train, y_train in train_loader:
            x_train = x_train.to(self.device)
            y_train = y_train.to(self.device)

            # Get validation batch for architecture update
            try:
                x_val, y_val = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader)
                x_val, y_val = next(val_iter)
            x_val = x_val.to(self.device)
            y_val = y_val.to(self.device)

            # Step 1: Update architecture parameters (outer loop)
            self.arch_optimizer.step(
                (x_train, y_train), (x_val, y_val), self.w_optimizer,
            )

            # Step 2: Update network weights (inner loop)
            self.w_optimizer.zero_grad()
            logits = self.model(x_train)
            loss = F.cross_entropy(logits, y_train)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.weight_parameters(), self.grad_clip)
            self.w_optimizer.step()

            total_loss += loss.item() * x_train.size(0)
            correct += (logits.argmax(1) == y_train).sum().item()
            total += x_train.size(0)

        return total_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in val_loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        self.model.train()
        return total_loss / max(total, 1), correct / max(total, 1)

    def _make_synthetic_loaders(self) -> tuple[DataLoader, DataLoader]:
        """Create small random dataset for quick testing."""
        from torch.utils.data import TensorDataset
        n = 256
        x = torch.randn(n, 3, 32, 32)
        y = torch.randint(0, 10, (n,))
        ds = TensorDataset(x, y)
        half = n // 2
        train_ds = TensorDataset(x[:half], y[:half])
        val_ds = TensorDataset(x[half:], y[half:])
        return (DataLoader(train_ds, batch_size=32, shuffle=True),
                DataLoader(val_ds, batch_size=32))
