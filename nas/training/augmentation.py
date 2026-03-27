"""Data augmentation strategies for NAS training.

Includes Cutout and a simplified AutoAugment policy for CIFAR.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


class Cutout:
    """Randomly mask out a square patch of the image (DeVries & Taylor, 2017).

    Applied as a transform *after* ToTensor + Normalize.
    """

    def __init__(self, length: int = 16):
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """img: (C, H, W) tensor."""
        _, h, w = img.shape
        mask = torch.ones_like(img)

        cy = random.randint(0, h - 1)
        cx = random.randint(0, w - 1)

        y1 = max(0, cy - self.length // 2)
        y2 = min(h, cy + self.length // 2)
        x1 = max(0, cx - self.length // 2)
        x2 = min(w, cx + self.length // 2)

        mask[:, y1:y2, x1:x2] = 0.0
        return img * mask

    def __repr__(self) -> str:
        return f"Cutout(length={self.length})"


# ---------------------------------------------------------------------------
# Simplified AutoAugment for CIFAR (Cubuk et al., 2019)
# ---------------------------------------------------------------------------

# Subset of policies that work well for CIFAR without extra dependencies
_CIFAR_POLICIES = [
    [("ShearX", 0.9, 4), ("Invert", 0.2, 3)],
    [("ShearY", 0.9, 8), ("Invert", 0.7, 5)],
    [("Rotate", 0.6, 3), ("TranslateY", 0.8, 6)],
    [("Brightness", 0.3, 7), ("TranslateX", 0.6, 6)],
    [("Contrast", 0.4, 5), ("AutoContrast", 0.9, 3)],
    [("Solarize", 0.3, 5), ("Equalize", 0.6, 4)],
    [("Color", 0.8, 4), ("Brightness", 0.3, 5)],
    [("ShearX", 0.4, 7), ("TranslateY", 0.3, 3)],
]


def _apply_op(img: Image.Image, op_name: str, magnitude: int) -> Image.Image:
    """Apply a single augmentation operation."""
    from PIL import ImageEnhance, ImageOps

    ranges = {
        "ShearX": np.linspace(0, 0.3, 10),
        "ShearY": np.linspace(0, 0.3, 10),
        "TranslateX": np.linspace(0, 10, 10),
        "TranslateY": np.linspace(0, 10, 10),
        "Rotate": np.linspace(0, 30, 10),
        "Brightness": np.linspace(0.1, 1.9, 10),
        "Color": np.linspace(0.1, 1.9, 10),
        "Contrast": np.linspace(0.1, 1.9, 10),
        "Sharpness": np.linspace(0.1, 1.9, 10),
        "Solarize": np.linspace(0, 256, 10),
        "AutoContrast": [0] * 10,
        "Equalize": [0] * 10,
        "Invert": [0] * 10,
    }

    mag = int(min(magnitude, 9))
    val = ranges.get(op_name, [0] * 10)[mag]

    if op_name == "ShearX":
        img = img.transform(img.size, Image.AFFINE, (1, val, 0, 0, 1, 0))
    elif op_name == "ShearY":
        img = img.transform(img.size, Image.AFFINE, (1, 0, 0, val, 1, 0))
    elif op_name == "TranslateX":
        img = img.transform(img.size, Image.AFFINE, (1, 0, val, 0, 1, 0))
    elif op_name == "TranslateY":
        img = img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, val))
    elif op_name == "Rotate":
        img = img.rotate(val)
    elif op_name == "Brightness":
        img = ImageEnhance.Brightness(img).enhance(val)
    elif op_name == "Color":
        img = ImageEnhance.Color(img).enhance(val)
    elif op_name == "Contrast":
        img = ImageEnhance.Contrast(img).enhance(val)
    elif op_name == "Sharpness":
        img = ImageEnhance.Sharpness(img).enhance(val)
    elif op_name == "Solarize":
        img = ImageOps.solarize(img, threshold=int(val))
    elif op_name == "AutoContrast":
        img = ImageOps.autocontrast(img)
    elif op_name == "Equalize":
        img = ImageOps.equalize(img)
    elif op_name == "Invert":
        img = ImageOps.invert(img)

    return img


class AutoAugmentCIFAR:
    """Simplified AutoAugment for CIFAR-10/100.

    Applied *before* ToTensor (operates on PIL images).
    """

    def __init__(self, policies: list | None = None):
        self.policies = policies or _CIFAR_POLICIES

    def __call__(self, img: Image.Image) -> Image.Image:
        policy = random.choice(self.policies)
        for op_name, prob, magnitude in policy:
            if random.random() < prob:
                img = _apply_op(img, op_name, magnitude)
        return img

    def __repr__(self) -> str:
        return f"AutoAugmentCIFAR(num_policies={len(self.policies)})"
