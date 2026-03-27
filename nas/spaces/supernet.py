"""One-shot supernet with weight sharing.

The supernet contains *all* candidate operations on every edge, with shared
weights.  During one-shot evaluation we sample a sub-architecture and run the
forward pass through only the selected operations — their weights are shared
across all architectures that use them.
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nas.spaces.operations import OPS, PRIMITIVES, ReLUConvBN


class SuperNetCell(nn.Module):
    """Supernet cell — every edge keeps all ops but only one is active per forward."""

    def __init__(self, num_nodes: int, C_pp: int, C_p: int, C: int, reduction: bool):
        super().__init__()
        self.num_nodes = num_nodes
        self.reduction = reduction
        self.preprocess0 = ReLUConvBN(C_pp, C, 1, 1, 0) if C_pp != C else nn.Identity()
        self.preprocess1 = ReLUConvBN(C_p, C, 1, 1, 0) if C_p != C else nn.Identity()

        self.edge_ops = nn.ModuleDict()
        for i in range(num_nodes):
            dst = i + 2
            for j in range(dst):
                stride = 2 if reduction and j < 2 else 1
                ops = nn.ModuleDict()
                for name in PRIMITIVES:
                    ops[name] = OPS[name](C, stride, affine=True)
                self.edge_ops[f"{j}_{dst}"] = ops

        self._concat = list(range(2, 2 + num_nodes))

    def forward(self, s0: torch.Tensor, s1: torch.Tensor,
                edge_selection: dict[str, str]) -> torch.Tensor:
        """
        Args:
            edge_selection: mapping "j_dst" -> op_name for each active edge.
                            Missing edges are treated as zero.
        """
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        states = [s0, s1]

        for i in range(self.num_nodes):
            dst = i + 2
            incoming = []
            for j in range(dst):
                key = f"{j}_{dst}"
                op_name = edge_selection.get(key)
                if op_name and op_name != "none":
                    incoming.append(self.edge_ops[key][op_name](states[j]))
            states.append(sum(incoming) if incoming else torch.zeros_like(s0))

        return torch.cat([states[k] for k in self._concat], dim=1)


class SuperNet(nn.Module):
    """Weight-sharing supernet for one-shot NAS evaluation."""

    def __init__(self, C_in: int = 3, num_classes: int = 10, num_cells: int = 8,
                 num_nodes: int = 4, init_channels: int = 16):
        super().__init__()
        self.num_cells = num_cells
        self.num_nodes = num_nodes
        C = init_channels
        C_curr = C * 3

        self.stem = nn.Sequential(
            nn.Conv2d(C_in, C_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(C_curr),
        )

        reduction_cells = {num_cells // 3, 2 * num_cells // 3}
        self.cells = nn.ModuleList()
        self._is_reduction: list[bool] = []
        C_pp, C_p = C_curr, C_curr
        C_cur = C
        for idx in range(num_cells):
            red = idx in reduction_cells
            if red:
                C_cur *= 2
            cell = SuperNetCell(num_nodes, C_pp, C_p, C_cur, red)
            self.cells.append(cell)
            self._is_reduction.append(red)
            C_pp = C_p
            C_p = num_nodes * C_cur

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_p, num_classes)

    def sample_architecture(self, rng: random.Random | None = None) -> dict[str, Any]:
        """Sample a random sub-architecture (edge selections for all cells)."""
        rng = rng or random.Random()
        normal_sel: dict[str, str] = {}
        reduce_sel: dict[str, str] = {}
        for i in range(self.num_nodes):
            dst = i + 2
            # Select top-2 random edges per node
            sources = list(range(dst))
            chosen = rng.sample(sources, min(2, len(sources)))
            for j in chosen:
                key = f"{j}_{dst}"
                op = rng.choice([p for p in PRIMITIVES if p != "none"])
                normal_sel[key] = op
                reduce_sel[key] = rng.choice([p for p in PRIMITIVES if p != "none"])
        return {"normal": normal_sel, "reduce": reduce_sel}

    def forward(self, x: torch.Tensor, arch: dict[str, Any]) -> torch.Tensor:
        s0 = s1 = self.stem(x)
        for cell, is_red in zip(self.cells, self._is_reduction):
            sel = arch["reduce"] if is_red else arch["normal"]
            s0, s1 = s1, cell(s0, s1, sel)
        out = self.global_pool(s1).view(s1.size(0), -1)
        return self.classifier(out)
