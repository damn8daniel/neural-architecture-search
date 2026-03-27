"""Abstract base class for all NAS search strategies."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class SearchResult:
    """Result of an architecture search run."""
    architecture: Any                           # genotype or encoding
    validation_accuracy: float = 0.0
    test_accuracy: float = 0.0
    num_params: int = 0
    flops: int = 0
    latency_ms: float = 0.0
    search_time_seconds: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseSearcher(ABC):
    """Interface that every search strategy must implement."""

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self._start_time: float = 0.0
        self.history: list[dict[str, Any]] = []

    @abstractmethod
    def search(self, **kwargs: Any) -> SearchResult:
        """Run the architecture search and return the best result."""
        ...

    def _log_step(self, epoch: int, **metrics: Any) -> None:
        entry = {"epoch": epoch, "wall_time": time.time() - self._start_time}
        entry.update(metrics)
        self.history.append(entry)

    def _start_timer(self) -> None:
        self._start_time = time.time()

    def _elapsed(self) -> float:
        return time.time() - self._start_time
