"""Cell-based search space (NASNet-style).

A cell is a DAG of *nodes*.  The first two nodes are the inputs (from the two
previous cells).  Each intermediate node selects two predecessor nodes and an
operation on each edge.  The output node concatenates all intermediate nodes
along the channel dimension.

Two types of cells are searched: **normal** (stride-1) and **reduction**
(stride-2 on the input edges from the cell inputs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nas.spaces.operations import OPS, PRIMITIVES, FactorizedReduce, ReLUConvBN


class Genotype(NamedTuple):
    """Discrete architecture description (human-readable)."""
    normal: list[tuple[str, int]]   # [(op_name, input_node_idx), ...] for each edge
    normal_concat: list[int]        # which intermediate nodes to concat
    reduce: list[tuple[str, int]]
    reduce_concat: list[int]


# ---------------------------------------------------------------------------
# Mixed operation (continuous relaxation for DARTS)
# ---------------------------------------------------------------------------

class MixedOp(nn.Module):
    """Weighted sum of candidate operations — the core of DARTS relaxation."""

    def __init__(self, C: int, stride: int):
        super().__init__()
        self._ops = nn.ModuleList()
        for name in PRIMITIVES:
            op = OPS[name](C, stride, affine=False)
            self._ops.append(op)

    def forward(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return sum(w * op(x) for w, op in zip(weights, self._ops))


# ---------------------------------------------------------------------------
# Cell
# ---------------------------------------------------------------------------

class SearchCell(nn.Module):
    """A single differentiable cell used during architecture search."""

    def __init__(self, num_nodes: int, C_pp: int, C_p: int, C: int, reduction: bool):
        """
        Args:
            num_nodes: number of intermediate nodes.
            C_pp: channels from cell_{k-2}.
            C_p: channels from cell_{k-1}.
            C: cell's internal channel width.
            reduction: whether this is a reduction cell.
        """
        super().__init__()
        self.reduction = reduction
        self.num_nodes = num_nodes

        # Pre-processing: align channel counts from previous cells
        if C_pp != C:
            self.preprocess0 = ReLUConvBN(C_pp, C, 1, 1, 0, affine=False)
        else:
            self.preprocess0 = nn.Identity()
        if C_p != C:
            self.preprocess1 = ReLUConvBN(C_p, C, 1, 1, 0, affine=False)
        else:
            self.preprocess1 = nn.Identity()

        # Build edges: each intermediate node i can take input from any node j < i+2
        self._ops = nn.ModuleList()
        self._edge_indices: list[tuple[int, int]] = []  # (src_node, dst_node)
        for i in range(num_nodes):
            dst = i + 2  # first two are inputs
            for j in range(dst):
                stride = 2 if reduction and j < 2 else 1
                self._ops.append(MixedOp(C, stride))
                self._edge_indices.append((j, dst))

        self._concat = list(range(2, 2 + num_nodes))

    @property
    def num_edges(self) -> int:
        return len(self._ops)

    def forward(self, s0: torch.Tensor, s1: torch.Tensor,
                alphas: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s0, s1: outputs of previous two cells.
            alphas: architecture weights of shape (num_edges, num_ops).
        """
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        states = [s0, s1]

        offset = 0
        for i in range(self.num_nodes):
            dst = i + 2
            incoming = []
            for j in range(dst):
                weights = F.softmax(alphas[offset], dim=-1)
                incoming.append(self._ops[offset](states[j], weights))
                offset += 1
            states.append(sum(incoming))

        return torch.cat([states[k] for k in self._concat], dim=1)


# ---------------------------------------------------------------------------
# CellSearchSpace — wraps cells into a full searchable network
# ---------------------------------------------------------------------------

class CellSearchSpace(nn.Module):
    """Full network built from stacked SearchCells for DARTS-style search."""

    def __init__(
        self,
        C_in: int = 3,
        num_classes: int = 10,
        num_cells: int = 8,
        num_nodes: int = 4,
        init_channels: int = 16,
        stem_multiplier: int = 3,
        operations: list[str] | None = None,
    ):
        super().__init__()
        self.num_cells = num_cells
        self.num_nodes = num_nodes
        C = init_channels
        C_curr = C * stem_multiplier

        self.stem = nn.Sequential(
            nn.Conv2d(C_in, C_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(C_curr),
        )

        # Determine which cells are reduction cells (1/3, 2/3)
        reduction_cells = {num_cells // 3, 2 * num_cells // 3}

        self.cells = nn.ModuleList()
        C_pp, C_p, C_curr = C_curr, C_curr, C
        for cell_idx in range(num_cells):
            reduction = cell_idx in reduction_cells
            if reduction:
                C_curr *= 2
            cell = SearchCell(num_nodes, C_pp, C_p, C_curr, reduction)
            self.cells.append(cell)
            C_pp = C_p
            C_p = num_nodes * C_curr  # concat of all intermediate nodes

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_p, num_classes)

        # Architecture parameters
        num_edges = sum(i + 2 for i in range(num_nodes))  # edges per cell
        num_ops = len(PRIMITIVES)
        self.alpha_normal = nn.Parameter(1e-3 * torch.randn(num_edges, num_ops))
        self.alpha_reduce = nn.Parameter(1e-3 * torch.randn(num_edges, num_ops))

    def arch_parameters(self) -> list[nn.Parameter]:
        return [self.alpha_normal, self.alpha_reduce]

    def weight_parameters(self) -> list[nn.Parameter]:
        arch_set = set(id(p) for p in self.arch_parameters())
        return [p for p in self.parameters() if id(p) not in arch_set]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = s1 = self.stem(x)
        for cell in self.cells:
            alphas = self.alpha_reduce if cell.reduction else self.alpha_normal
            s0, s1 = s1, cell(s0, s1, alphas)
        out = self.global_pool(s1).view(s1.size(0), -1)
        return self.classifier(out)

    def genotype(self) -> Genotype:
        """Derive the discrete genotype from continuous architecture weights."""
        def _parse(alphas: torch.Tensor) -> tuple[list[tuple[str, int]], list[int]]:
            gene: list[tuple[str, int]] = []
            offset = 0
            for i in range(self.num_nodes):
                dst = i + 2
                # For each intermediate node, select the top-2 strongest edges
                edge_strengths: list[tuple[float, int, int]] = []
                for j in range(dst):
                    w = F.softmax(alphas[offset], dim=-1)
                    # Exclude 'none' op when ranking
                    none_idx = PRIMITIVES.index("none") if "none" in PRIMITIVES else -1
                    for op_idx, op_name in enumerate(PRIMITIVES):
                        if op_idx == none_idx:
                            continue
                        edge_strengths.append((w[op_idx].item(), j, op_idx))
                    offset += 1
                # Top-2 edges for this node
                edge_strengths.sort(reverse=True)
                for _, src, op_idx in edge_strengths[:2]:
                    gene.append((PRIMITIVES[op_idx], src))

            n_concat = list(range(2, 2 + self.num_nodes))
            return gene, n_concat

        with torch.no_grad():
            normal, normal_concat = _parse(self.alpha_normal)
            reduce, reduce_concat = _parse(self.alpha_reduce)
        return Genotype(normal=normal, normal_concat=normal_concat,
                        reduce=reduce, reduce_concat=reduce_concat)

    def discretize(self) -> DiscreteCell:
        """Build a fixed-architecture network from the learned genotype."""
        return DiscreteCell(self.genotype(), self.num_cells, self.num_nodes,
                            C_in=3, num_classes=self.classifier.out_features,
                            init_channels=self.stem[0].out_channels // 3)


# ---------------------------------------------------------------------------
# Discrete (fixed) architecture for evaluation
# ---------------------------------------------------------------------------

class _FixedCell(nn.Module):
    """Cell with a fixed genotype (no architecture parameters)."""

    def __init__(self, genotype_edges: list[tuple[str, int]], num_nodes: int,
                 C_pp: int, C_p: int, C: int, reduction: bool):
        super().__init__()
        self.num_nodes = num_nodes
        self.reduction = reduction

        self.preprocess0 = ReLUConvBN(C_pp, C, 1, 1, 0)
        self.preprocess1 = ReLUConvBN(C_p, C, 1, 1, 0)

        self._ops = nn.ModuleList()
        self._indices: list[int] = []
        edge_iter = iter(genotype_edges)
        for i in range(num_nodes):
            for _ in range(2):  # top-2 edges per node
                op_name, src = next(edge_iter)
                stride = 2 if reduction and src < 2 else 1
                op = OPS[op_name](C, stride, affine=True)
                self._ops.append(op)
                self._indices.append(src)

        self._concat = list(range(2, 2 + num_nodes))

    def forward(self, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        states = [s0, s1]
        for i in range(self.num_nodes):
            h1 = self._ops[2 * i](states[self._indices[2 * i]])
            h2 = self._ops[2 * i + 1](states[self._indices[2 * i + 1]])
            states.append(h1 + h2)
        return torch.cat([states[k] for k in self._concat], dim=1)


class DiscreteCell(nn.Module):
    """Full network with a fixed (discrete) architecture — for final training."""

    def __init__(self, genotype: Genotype, num_cells: int = 8, num_nodes: int = 4,
                 C_in: int = 3, num_classes: int = 10, init_channels: int = 16):
        super().__init__()
        self.genotype = genotype
        C = init_channels
        C_curr = C * 3

        self.stem = nn.Sequential(
            nn.Conv2d(C_in, C_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(C_curr),
        )

        reduction_cells = {num_cells // 3, 2 * num_cells // 3}
        self.cells = nn.ModuleList()
        C_pp, C_p, C_curr = C_curr, C_curr, C
        for cell_idx in range(num_cells):
            reduction = cell_idx in reduction_cells
            if reduction:
                C_curr *= 2
            edges = genotype.reduce if reduction else genotype.normal
            cell = _FixedCell(edges, num_nodes, C_pp, C_p, C_curr, reduction)
            self.cells.append(cell)
            C_pp = C_p
            C_p = num_nodes * C_curr

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_p, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = s1 = self.stem(x)
        for cell in self.cells:
            s0, s1 = s1, cell(s0, s1)
        out = self.global_pool(s1).view(s1.size(0), -1)
        return self.classifier(out)
