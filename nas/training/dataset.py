"""Dataset loaders for CIFAR-10 and CIFAR-100 with NAS-appropriate augmentations."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

from nas.training.augmentation import Cutout, AutoAugmentCIFAR


CIFAR_MEAN = {
    "cifar10": (0.4914, 0.4822, 0.4465),
    "cifar100": (0.5071, 0.4867, 0.4408),
}
CIFAR_STD = {
    "cifar10": (0.2470, 0.2435, 0.2616),
    "cifar100": (0.2675, 0.2565, 0.2761),
}


def get_dataloaders(
    dataset_name: str = "cifar10",
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    cutout_length: int = 16,
    auto_augment: bool = True,
    val_fraction: float = 0.5,
    download: bool = True,
) -> dict[str, DataLoader]:
    """Build train / val / test data loaders for CIFAR.

    During **search**, the original training set is split in half into
    train (for weights) and val (for architecture parameters).
    During **evaluation**, the full training set is used.

    Returns:
        dict with keys "train", "val", "test".
    """
    mean = CIFAR_MEAN.get(dataset_name, CIFAR_MEAN["cifar10"])
    std = CIFAR_STD.get(dataset_name, CIFAR_STD["cifar10"])

    # Training transforms
    train_transforms: list[Any] = []
    if auto_augment:
        train_transforms.append(AutoAugmentCIFAR())
    train_transforms += [
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ]
    if cutout_length > 0:
        train_transforms.append(Cutout(cutout_length))
    train_transform = T.Compose(train_transforms)

    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    ds_cls = torchvision.datasets.CIFAR10 if dataset_name == "cifar10" else torchvision.datasets.CIFAR100

    full_train = ds_cls(root=root, train=True, download=download, transform=train_transform)
    test_ds = ds_cls(root=root, train=False, download=download, transform=test_transform)

    # Split training set for search
    n = len(full_train)
    n_val = int(n * val_fraction)
    n_train = n - n_val
    indices = list(range(n))
    # Deterministic split
    torch.manual_seed(0)
    perm = torch.randperm(n).tolist()
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    train_ds = Subset(full_train, train_idx)
    # Val set with test-time transforms
    val_full = ds_cls(root=root, train=True, download=False, transform=test_transform)
    val_ds = Subset(val_full, val_idx)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True, drop_last=True),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True),
    }
    return loaders
