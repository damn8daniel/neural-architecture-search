"""Latency profiler — measure wall-clock inference time.

Runs multiple warmup + timed iterations and reports mean, std, p50, p95, p99.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def measure_latency(
    model: nn.Module,
    input_size: tuple[int, ...] = (1, 3, 32, 32),
    device: torch.device | str = "cpu",
    warmup: int = 10,
    iterations: int = 100,
    use_cuda_sync: bool = True,
) -> dict[str, Any]:
    """Profile inference latency.

    Args:
        model: the model to profile.
        input_size: shape of the input tensor (including batch dimension).
        device: device to run on.
        warmup: number of warmup iterations (not timed).
        iterations: number of timed iterations.
        use_cuda_sync: whether to call torch.cuda.synchronize() (for GPU).

    Returns:
        dict with latency statistics in milliseconds.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    is_cuda = device.type == "cuda"

    x = torch.randn(*input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    if is_cuda and use_cuda_sync:
        torch.cuda.synchronize()

    # Timed iterations
    timings: list[float] = []
    with torch.no_grad():
        for _ in range(iterations):
            if is_cuda and use_cuda_sync:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if is_cuda and use_cuda_sync:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000)  # ms

    arr = np.array(timings)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "iterations": iterations,
        "batch_size": input_size[0],
        "throughput_samples_per_sec": input_size[0] * 1000.0 / float(arr.mean()),
    }
