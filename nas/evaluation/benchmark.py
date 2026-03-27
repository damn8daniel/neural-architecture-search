"""Full benchmark suite — combines FLOPs, parameters, latency, and accuracy."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nas.evaluation.flops import count_flops, count_parameters
from nas.evaluation.latency import measure_latency

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Complete benchmark results for a single architecture."""
    name: str = ""
    total_params: int = 0
    trainable_params: int = 0
    total_flops: int = 0
    flops_m: float = 0.0
    params_m: float = 0.0
    latency_mean_ms: float = 0.0
    latency_p95_ms: float = 0.0
    throughput: float = 0.0
    val_accuracy: float = 0.0
    test_accuracy: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params_M": round(self.params_m, 2),
            "flops_M": round(self.flops_m, 2),
            "latency_mean_ms": round(self.latency_mean_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "throughput_sps": round(self.throughput, 1),
            "val_accuracy": round(self.val_accuracy, 4),
            "test_accuracy": round(self.test_accuracy, 4),
        }


class BenchmarkSuite:
    """Run a full benchmark on one or more models."""

    def __init__(self, device: torch.device | str = "cpu",
                 input_size: tuple[int, ...] = (1, 3, 32, 32)):
        self.device = torch.device(device)
        self.input_size = input_size

    def benchmark(
        self,
        model: nn.Module,
        name: str = "model",
        val_loader: DataLoader | None = None,
        test_loader: DataLoader | None = None,
    ) -> BenchmarkResult:
        """Run full benchmark on a single model."""
        model = model.to(self.device)

        # Parameters
        params_info = count_parameters(model)

        # FLOPs
        flops_info = count_flops(model, self.input_size, self.device)

        # Latency
        lat_info = measure_latency(model, self.input_size, self.device)

        # Accuracy (if loaders provided)
        val_acc = self._evaluate(model, val_loader) if val_loader else 0.0
        test_acc = self._evaluate(model, test_loader) if test_loader else 0.0

        result = BenchmarkResult(
            name=name,
            total_params=params_info["total_params"],
            trainable_params=params_info["trainable_params"],
            total_flops=flops_info["total_flops"],
            flops_m=flops_info["total_mflops"],
            params_m=params_info["total_m"],
            latency_mean_ms=lat_info["mean_ms"],
            latency_p95_ms=lat_info["p95_ms"],
            throughput=lat_info["throughput_samples_per_sec"],
            val_accuracy=val_acc,
            test_accuracy=test_acc,
        )

        logger.info(
            f"Benchmark [{name}]: {result.params_m:.2f}M params, "
            f"{result.flops_m:.1f}M FLOPs, {result.latency_mean_ms:.2f}ms"
        )
        return result

    def compare(
        self,
        models: dict[str, nn.Module],
        val_loader: DataLoader | None = None,
        test_loader: DataLoader | None = None,
    ) -> list[BenchmarkResult]:
        """Benchmark and compare multiple models."""
        results = []
        for name, model in models.items():
            results.append(self.benchmark(model, name, val_loader, test_loader))
        # Sort by accuracy descending
        results.sort(key=lambda r: r.val_accuracy, reverse=True)
        return results

    @torch.no_grad()
    def _evaluate(self, model: nn.Module, loader: DataLoader) -> float:
        model.eval()
        correct = 0
        total = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        return correct / max(total, 1)
