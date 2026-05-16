"""
data_utils.py — CIFAR-10 loading + dataset sharding across N workers.

Each worker receives a non-overlapping shard of the training set.
The test set is replicated on every node for evaluation.
"""

import os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from typing import Tuple


# ─── Transforms ────────────────────────────────────────────────────────────────
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2023, 0.1994, 0.2010)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])


def get_data_loaders(
    workload: str,
    rank: int,
    world_size: int,
    batch_size: int = 32,
    data_root: str = "./data",
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, test_loader) for a given worker rank.

    The training set is split into world_size non-overlapping shards;
    this worker receives shard[rank]. The test set is full on every node.

    For workload='logistic', images are NOT pre-flattened here;
    the model's forward() handles flattening so we can reuse the same loader.
    """
    os.makedirs(data_root, exist_ok=True)

    train_dataset = datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform
    )

    # Shard training data evenly across workers
    n = len(train_dataset)
    shard_size = n // world_size
    start = rank * shard_size
    end   = start + shard_size if rank < world_size - 1 else n  # last worker gets remainder
    indices = list(range(start, end))
    train_subset = Subset(train_dataset, indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, test_loader


def get_single_machine_loaders(
    batch_size: int = 32,
    data_root: str = "./data",
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Full dataset loaders for single-machine baseline."""
    os.makedirs(data_root, exist_ok=True)
    train_dataset = datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def dataset_info(rank: int, world_size: int):
    """Print sharding info for this worker."""
    train_ds = datasets.CIFAR10(root="./data", train=True, download=True,
                                 transform=train_transform)
    n = len(train_ds)
    shard = n // world_size
    print(f"  Dataset: CIFAR-10  |  Total train: {n}  |  Workers: {world_size}")
    print(f"  This node (rank={rank}): samples {rank*shard}–{min((rank+1)*shard, n)}")
    print(f"  Local shard size: {min(shard, n - rank*shard)} samples")


if __name__ == "__main__":
    print("Testing data loaders...")
    train_l, test_l = get_single_machine_loaders(batch_size=32)
    imgs, labels = next(iter(train_l))
    print(f"Batch shape: {imgs.shape},  Labels: {labels[:8].tolist()}")
    print(f"Train batches: {len(train_l)},  Test batches: {len(test_l)}")
    for r in range(3):
        tl, _ = get_data_loaders("cnn", rank=r, world_size=3, batch_size=32)
        print(f"Rank {r}: {len(tl)} batches ({len(tl.dataset)} samples)")