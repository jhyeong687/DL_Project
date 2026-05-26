from __future__ import annotations

from pathlib import Path

import torch
from torchvision import datasets, transforms


def build_transforms(image_size: int, augment: bool) -> dict[str, transforms.Compose]:
    train_ops = [
        transforms.Resize((image_size, image_size)),
    ]
    if augment:
        train_ops.extend(
            [
                transforms.RandomRotation(8),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.05),
            ]
        )
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_ops = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return {
        "train": transforms.Compose(train_ops),
        "val": transforms.Compose(eval_ops),
        "test": transforms.Compose(eval_ops),
    }


def load_image_folders(data_dir: str | Path, image_size: int, augment: bool):
    data_dir = Path(data_dir)
    tx = build_transforms(image_size, augment)
    datasets_by_split = {
        split: datasets.ImageFolder(data_dir / split, transform=tx[split])
        for split in ["train", "val", "test"]
    }
    return datasets_by_split


def class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(dataset.targets), minlength=len(dataset.classes)).float()
    weights = counts.sum() / counts.clamp_min(1)
    return weights / weights.mean()

