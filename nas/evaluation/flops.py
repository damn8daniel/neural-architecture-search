"""FLOPs and parameter counter by tracing operations.

Instead of relying on external profilers, we register forward hooks on
every module and compute FLOPs analytically based on the operation type
and tensor shapes.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _conv2d_flops(module: nn.Conv2d, input: torch.Tensor, output: torch.Tensor) -> int:
    """FLOPs for a Conv2d layer: 2 * K_h * K_w * C_in * C_out * H_out * W_out / groups."""
    batch, C_out, H_out, W_out = output.shape
    K_h, K_w = module.kernel_size
    C_in = module.in_channels
    groups = module.groups
    flops_per_sample = 2 * K_h * K_w * (C_in // groups) * C_out * H_out * W_out
    if module.bias is not None:
        flops_per_sample += C_out * H_out * W_out
    return flops_per_sample


def _linear_flops(module: nn.Linear, input: torch.Tensor, output: torch.Tensor) -> int:
    """FLOPs for a Linear layer: 2 * in_features * out_features."""
    flops = 2 * module.in_features * module.out_features
    if module.bias is not None:
        flops += module.out_features
    return flops


def _bn_flops(module: nn.BatchNorm2d, input: torch.Tensor, output: torch.Tensor) -> int:
    """BatchNorm: 2 ops per element (subtract mean, divide by std) + affine (2 more)."""
    numel = output[0].numel() if output.dim() > 1 else output.numel()
    return 4 * numel


def _pool_flops(module: nn.Module, input: torch.Tensor, output: torch.Tensor) -> int:
    """Pooling: ~1 op per output element * kernel_size."""
    if hasattr(module, "kernel_size"):
        k = module.kernel_size
        if isinstance(k, tuple):
            k = k[0] * k[1]
        else:
            k = k * k
    else:
        k = 1
    return output[0].numel() * k


def _relu_flops(module: nn.Module, input: torch.Tensor, output: torch.Tensor) -> int:
    """ReLU: 1 comparison per element."""
    return output[0].numel() if output.dim() > 1 else output.numel()


# Registry of supported module types
_FLOPS_HANDLERS: dict[type, Any] = {
    nn.Conv2d: _conv2d_flops,
    nn.Linear: _linear_flops,
    nn.BatchNorm2d: _bn_flops,
    nn.BatchNorm1d: _bn_flops,
    nn.MaxPool2d: _pool_flops,
    nn.AvgPool2d: _pool_flops,
    nn.AdaptiveAvgPool2d: _pool_flops,
    nn.ReLU: _relu_flops,
}


def count_flops(
    model: nn.Module,
    input_size: tuple[int, ...] = (1, 3, 32, 32),
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Count FLOPs by running a forward pass with hooks on every module.

    Returns:
        dict with "total_flops", "total_mflops", and per-layer breakdown.
    """
    device = torch.device(device)
    model = model.to(device).eval()

    flops_per_layer: list[dict[str, Any]] = []
    hooks = []

    def _make_hook(name: str, handler: Any):
        def hook_fn(module: nn.Module, inp: Any, out: Any) -> None:
            # Handle tuple inputs
            if isinstance(inp, tuple):
                inp_tensor = inp[0]
            else:
                inp_tensor = inp
            if isinstance(out, tuple):
                out_tensor = out[0]
            else:
                out_tensor = out
            f = handler(module, inp_tensor, out_tensor)
            flops_per_layer.append({"name": name, "type": type(module).__name__, "flops": f})
        return hook_fn

    for name, module in model.named_modules():
        handler = _FLOPS_HANDLERS.get(type(module))
        if handler is not None:
            hooks.append(module.register_forward_hook(_make_hook(name, handler)))

    with torch.no_grad():
        x = torch.randn(*input_size, device=device)
        model(x)

    for h in hooks:
        h.remove()

    total = sum(entry["flops"] for entry in flops_per_layer)
    return {
        "total_flops": total,
        "total_mflops": total / 1e6,
        "per_layer": flops_per_layer,
    }


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Count total and per-layer parameters."""
    total = 0
    trainable = 0
    per_layer: list[dict[str, Any]] = []

    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
        per_layer.append({
            "name": name,
            "shape": list(param.shape),
            "params": n,
            "trainable": param.requires_grad,
        })

    return {
        "total_params": total,
        "trainable_params": trainable,
        "total_m": total / 1e6,
        "per_layer": per_layer,
    }
