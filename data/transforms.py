"""
transforms.py
-------------
Defines normalization and augmentation pipelines for CIFAR-10, SVHN,
MNIST and Fashion-MNIST.

CIFAR-10 uses stronger augmentation than MNIST because the dataset is
harder and benefits more from regularization during training.
"""

from torchvision import transforms


# Dataset statistics (mean, std) per channel
MNIST_MEAN        = (0.1307,)
MNIST_STD         = (0.3081,)

FASHION_MEAN      = (0.2860,)
FASHION_STD       = (0.3530,)

# CIFAR-10 RGB stats (computed over 50k training images)
CIFAR10_MEAN      = (0.4914, 0.4822, 0.4465)
CIFAR10_STD       = (0.2023, 0.1994, 0.2010)

# SVHN RGB stats
SVHN_MEAN         = (0.4377, 0.4438, 0.4728)
SVHN_STD          = (0.1980, 0.2010, 0.1970)


def get_transforms(dataset_name: str, split: str) -> transforms.Compose:
    """
    Returns the appropriate transform pipeline.

    Args:
        dataset_name: "cifar10", "svhn", "mnist", or "fashion_mnist"
        split:        "train" or "test"

    Returns:
        torchvision.transforms.Compose
    """
    dataset_name = dataset_name.lower()

    if dataset_name == "cifar10":
        mean, std = CIFAR10_MEAN, CIFAR10_STD
        if split == "train":
            return transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    elif dataset_name == "svhn":
        mean, std = SVHN_MEAN, SVHN_STD
        # SVHN is always used as OOD — no augmentation
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    elif dataset_name == "mnist":
        mean, std = MNIST_MEAN, MNIST_STD
        if split == "train":
            return transforms.Compose([
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    elif dataset_name == "fashion_mnist":
        mean, std = FASHION_MEAN, FASHION_STD
        if split == "train":
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    else:
        raise ValueError(
            f"Unknown dataset: '{dataset_name}'. "
            f"Choose from: cifar10, svhn, mnist, fashion_mnist."
        )
