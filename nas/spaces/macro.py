"""Macro search space — searches over whole-network topology.

Instead of repeating identical cells, the macro space directly specifies
the number of layers, channel widths, block types (residual, plain, bottleneck),
and downsampling positions.

An architecture is encoded as a flat integer vector (a *genotype*) that is
easy to evolve, cross-over, and mutate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

class MacroGenotype(NamedTuple):
    """Flat encoding of a macro architecture."""
    num_layers: int                       # total number of blocks
    channels: list[int]                   # channel width per layer
    block_types: list[int]                # 0=plain, 1=residual, 2=bottleneck
    downsample_positions: list[bool]      # whether each layer downsamples


BLOCK_TYPES = ["plain", "residual", "bottleneck"]
CHANNEL_OPTIONS = [16, 32, 48, 64, 96, 128, 192, 256]
MIN_LAYERS = 4
MAX_LAYERS = 20


def random_macro_genotype(rng: random.Random | None = None) -> MacroGenotype:
    """Sample a random macro architecture."""
    rng = rng or random.Random()
    n = rng.randint(MIN_LAYERS, MAX_LAYERS)
    channels = [rng.choice(CHANNEL_OPTIONS) for _ in range(n)]
    block_types = [rng.randint(0, len(BLOCK_TYPES) - 1) for _ in range(n)]
    # Allow up to 3 downsamples, evenly spaced
    num_ds = rng.randint(1, 3)
    ds_positions = [False] * n
    for idx in [n * (k + 1) // (num_ds + 1) for k in range(num_ds)]:
        if idx < n:
            ds_positions[idx] = True
    return MacroGenotype(n, channels, block_types, ds_positions)


def mutate_macro(geno: MacroGenotype, rng: random.Random | None = None) -> MacroGenotype:
    """Apply a single random mutation."""
    rng = rng or random.Random()
    n = geno.num_layers
    channels = list(geno.channels)
    block_types = list(geno.block_types)
    ds = list(geno.downsample_positions)

    choice = rng.randint(0, 3)
    if choice == 0 and n < MAX_LAYERS:
        # Add a layer
        pos = rng.randint(0, n)
        channels.insert(pos, rng.choice(CHANNEL_OPTIONS))
        block_types.insert(pos, rng.randint(0, 2))
        ds.insert(pos, False)
        n += 1
    elif choice == 1 and n > MIN_LAYERS:
        # Remove a layer
        pos = rng.randint(0, n - 1)
        channels.pop(pos)
        block_types.pop(pos)
        ds.pop(pos)
        n -= 1
    elif choice == 2:
        # Change a channel width
        pos = rng.randint(0, n - 1)
        channels[pos] = rng.choice(CHANNEL_OPTIONS)
    else:
        # Change a block type
        pos = rng.randint(0, n - 1)
        block_types[pos] = rng.randint(0, 2)

    return MacroGenotype(n, channels, block_types, ds)


def crossover_macro(a: MacroGenotype, b: MacroGenotype,
                    rng: random.Random | None = None) -> MacroGenotype:
    """Single-point crossover between two macro genotypes."""
    rng = rng or random.Random()
    min_len = min(a.num_layers, b.num_layers)
    point = rng.randint(1, max(min_len - 1, 1))
    channels = list(a.channels[:point]) + list(b.channels[point:b.num_layers])
    block_types = list(a.block_types[:point]) + list(b.block_types[point:b.num_layers])
    ds = list(a.downsample_positions[:point]) + list(b.downsample_positions[point:b.num_layers])
    n = len(channels)
    return MacroGenotype(n, channels, block_types, ds)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class PlainBlock(nn.Module):
    def __init__(self, C_in: int, C_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(C_in, C_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(C_out)
        self.conv2 = nn.Conv2d(C_out, C_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(C_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out)


class ResidualBlock(nn.Module):
    def __init__(self, C_in: int, C_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(C_in, C_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(C_out)
        self.conv2 = nn.Conv2d(C_out, C_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(C_out)
        self.shortcut = nn.Sequential()
        if stride != 1 or C_in != C_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class BottleneckBlock(nn.Module):
    expansion = 4

    def __init__(self, C_in: int, C_out: int, stride: int = 1):
        super().__init__()
        mid = max(C_out // self.expansion, 8)
        self.conv1 = nn.Conv2d(C_in, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, C_out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(C_out)
        self.shortcut = nn.Sequential()
        if stride != 1 or C_in != C_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(C_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x))


BLOCK_REGISTRY = [PlainBlock, ResidualBlock, BottleneckBlock]


# ---------------------------------------------------------------------------
# MacroSearchSpace — build a network from a MacroGenotype
# ---------------------------------------------------------------------------

class MacroSearchSpace(nn.Module):
    """Build a concrete model from a MacroGenotype."""

    def __init__(self, genotype: MacroGenotype, C_in: int = 3, num_classes: int = 10):
        super().__init__()
        self.genotype = genotype
        C_curr = genotype.channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(C_in, C_curr, 3, padding=1, bias=False),
            nn.BatchNorm2d(C_curr),
            nn.ReLU(inplace=True),
        )

        layers: list[nn.Module] = []
        for i in range(genotype.num_layers):
            C_out = genotype.channels[i]
            stride = 2 if genotype.downsample_positions[i] else 1
            block_cls = BLOCK_REGISTRY[genotype.block_types[i]]
            layers.append(block_cls(C_curr, C_out, stride))
            C_curr = C_out
        self.layers = nn.Sequential(*layers)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_curr, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layers(x)
        x = self.global_pool(x).view(x.size(0), -1)
        return self.classifier(x)
