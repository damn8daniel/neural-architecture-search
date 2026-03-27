"""Primitive operations for NAS search spaces.

Each operation maps a string name to a constructor that returns an nn.Module
accepting (C_in, stride, affine) arguments.  This keeps the search space
definition decoupled from any particular network topology.
"""

from __future__ import annotations

import enum
from typing import Callable

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helper modules
# ---------------------------------------------------------------------------

class ReLUConvBN(nn.Module):
    """ReLU -> Conv -> BN factored block."""

    def __init__(self, C_in: int, C_out: int, kernel_size: int, stride: int,
                 padding: int, affine: bool = True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_out, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class DilConv(nn.Module):
    """Dilated depthwise-separable convolution."""

    def __init__(self, C_in: int, C_out: int, kernel_size: int, stride: int,
                 padding: int, dilation: int, affine: bool = True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size, stride=stride, padding=padding,
                      dilation=dilation, groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, 1, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class SepConv(nn.Module):
    """Depthwise-separable convolution (applied twice, following DARTS)."""

    def __init__(self, C_in: int, C_out: int, kernel_size: int, stride: int,
                 padding: int, affine: bool = True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size, stride=stride, padding=padding,
                      groups=C_in, bias=False),
            nn.Conv2d(C_in, C_in, 1, bias=False),
            nn.BatchNorm2d(C_in, affine=affine),
            nn.ReLU(inplace=False),
            nn.Conv2d(C_in, C_in, kernel_size, stride=1, padding=padding,
                      groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, 1, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Identity(nn.Module):
    """Skip connection (identity when stride == 1, factored reduce otherwise)."""

    def __init__(self, C_in: int, C_out: int, stride: int, affine: bool = True):
        super().__init__()
        self.needs_reduce = stride != 1 or C_in != C_out
        if self.needs_reduce:
            self.reduce = FactorizedReduce(C_in, C_out, affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.needs_reduce:
            return self.reduce(x)
        return x


class Zero(nn.Module):
    """Zero operation — outputs a zero tensor (eliminates the edge)."""

    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            return x.mul(0.0)
        # Downsample spatially
        return x[:, :, ::self.stride, ::self.stride].mul(0.0)


class FactorizedReduce(nn.Module):
    """Reduce spatial dimensions by 2x while doubling channels, avoiding
    information loss from a single strided convolution."""

    def __init__(self, C_in: int, C_out: int, affine: bool = True):
        super().__init__()
        assert C_out % 2 == 0, f"C_out must be even, got {C_out}"
        self.relu = nn.ReLU(inplace=False)
        self.conv_1 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, bias=False)
        self.conv_2 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(C_out, affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(x)
        out = torch.cat([self.conv_1(x), self.conv_2(x[:, :, 1:, 1:])], dim=1)
        return self.bn(out)


class PoolBN(nn.Module):
    """Pooling followed by batch normalization."""

    def __init__(self, pool_type: str, C: int, kernel_size: int, stride: int,
                 padding: int, affine: bool = True):
        super().__init__()
        if pool_type == "max":
            self.pool = nn.MaxPool2d(kernel_size, stride=stride, padding=padding)
        elif pool_type == "avg":
            self.pool = nn.AvgPool2d(kernel_size, stride=stride, padding=padding,
                                     count_include_pad=False)
        else:
            raise ValueError(f"Unknown pool type: {pool_type}")
        self.bn = nn.BatchNorm2d(C, affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.pool(x))


# ---------------------------------------------------------------------------
# Operation registry
# ---------------------------------------------------------------------------

class OperationType(enum.Enum):
    NONE = "none"
    SKIP = "skip_connect"
    SEP_CONV_3 = "sep_conv_3x3"
    SEP_CONV_5 = "sep_conv_5x5"
    DIL_CONV_3 = "dil_conv_3x3"
    DIL_CONV_5 = "dil_conv_5x5"
    MAX_POOL_3 = "max_pool_3x3"
    AVG_POOL_3 = "avg_pool_3x3"


# Maps operation name -> factory(C, stride, affine) -> nn.Module
OPS: dict[str, Callable[..., nn.Module]] = {
    "none": lambda C, stride, affine: Zero(stride),
    "skip_connect": lambda C, stride, affine: Identity(C, C, stride, affine),
    "sep_conv_3x3": lambda C, stride, affine: SepConv(C, C, 3, stride, 1, affine),
    "sep_conv_5x5": lambda C, stride, affine: SepConv(C, C, 5, stride, 2, affine),
    "dil_conv_3x3": lambda C, stride, affine: DilConv(C, C, 3, stride, 2, 2, affine),
    "dil_conv_5x5": lambda C, stride, affine: DilConv(C, C, 5, stride, 4, 2, affine),
    "max_pool_3x3": lambda C, stride, affine: PoolBN("max", C, 3, stride, 1, affine),
    "avg_pool_3x3": lambda C, stride, affine: PoolBN("avg", C, 3, stride, 1, affine),
}

PRIMITIVES = list(OPS.keys())
NUM_OPS = len(PRIMITIVES)
