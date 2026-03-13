"""
loader.py
---------
Downloads and loads CIFAR-10, SVHN, MNIST and Fashion-MNIST datasets.
Returns train, val, test DataLoaders ready for training and evaluation.
Also provides a helper to load OOD data.
"""

import os
import ssl
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision.datasets import MNIST, FashionMNIST, CIFAR10, SVHN

from .transforms import get_transforms

# Fix SSL certificate verification failure on macOS
ssl._create_default_https_context = ssl._create_unverified_context


def _load_raw_dataset(dataset_name: str, data_dir: str, train: bool):
    """Downloads and returns a raw torchvision dataset."""
    name = dataset_name.lower()
    split_label = "train" if train else "test"
    transform = get_transforms(name, split_label)

    if name == "cifar10":
        return CIFAR10(root=data_dir, train=train, download=True, transform=transform)

    elif name == "svhn":
        # SVHN uses "train"/"test" split argument differently
        split = "train" if train else "test"
        return SVHN(root=data_dir, split=split, download=True, transform=transform)

    elif name == "mnist":
        return MNIST(root=data_dir, train=train, download=True, transform=transform)

    elif name == "fashion_mnist":
        return FashionMNIST(root=data_dir, train=train, download=True, transform=transform)

    else:
        raise ValueError(
            f"Unknown dataset: '{dataset_name}'. "
            f"Choose from: cifar10, svhn, mnist, fashion_mnist."
        )


def get_dataloaders(
    dataset_name: str = "cifar10",
    data_dir: str = "./outputs/data",
    val_split: float = 0.1,
    batch_size: int = 128,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).

    The train set is split into train + val using val_split fraction.
    Validation always uses test transforms (no augmentation).

    Args:
        dataset_name: "cifar10", "mnist", or "fashion_mnist"
        data_dir:     Where to download/cache data
        val_split:    Fraction of training data used for validation
        batch_size:   Batch size for all loaders
        num_workers:  Dataloader worker processes
        seed:         Random seed for reproducible splits

    Returns:
        (train_loader, val_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)

    # Load raw splits
    full_train    = _load_raw_dataset(dataset_name, data_dir, train=True)
    test_dataset  = _load_raw_dataset(dataset_name, data_dir, train=False)

    # Train / Val split
    n_total = len(full_train)
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train, [n_train, n_val], generator=generator
    )

    # Val uses test transforms (no augmentation) — load a clean copy
    val_base = _load_raw_dataset(dataset_name, data_dir, train=True)
    val_base.transform = get_transforms(dataset_name, "test")
    val_dataset = Subset(val_base, val_dataset.indices)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    print(f"[DataLoader] {dataset_name.upper()}")
    print(f"  Train:      {len(train_dataset):,} samples")
    print(f"  Validation: {len(val_dataset):,} samples")
    print(f"  Test:       {len(test_dataset):,} samples")

    return train_loader, val_loader, test_loader


def get_ood_dataloader(
    ood_dataset_name: str = "svhn",
    data_dir: str = "./outputs/data",
    batch_size: int = 128,
    num_workers: int = 2,
    n_samples: int = None,
    seed: int = 42,
) -> DataLoader:
    """
    Returns a DataLoader for out-of-distribution data.

    Args:
        ood_dataset_name: Dataset to use as OOD source (e.g. "svhn")
        data_dir:         Cache directory
        batch_size:       Batch size
        num_workers:      Worker processes
        n_samples:        If set, randomly subsample this many examples
        seed:             Random seed for subsampling

    Returns:
        DataLoader
    """
    os.makedirs(data_dir, exist_ok=True)
    ood_dataset = _load_raw_dataset(ood_dataset_name, data_dir, train=False)

    if n_samples is not None and n_samples < len(ood_dataset):
        generator = torch.Generator().manual_seed(seed)
        indices   = torch.randperm(len(ood_dataset), generator=generator)[:n_samples].tolist()
        ood_dataset = Subset(ood_dataset, indices)

    print(f"[OOD DataLoader] {ood_dataset_name.upper()}: {len(ood_dataset):,} samples")

    return DataLoader(
        ood_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )
