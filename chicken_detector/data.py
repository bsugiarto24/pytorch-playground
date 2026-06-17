from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASS_NAMES = ("not_chicken", "chicken")


def image_transforms(image_size: int = 224, train: bool = False) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def make_dataset(root: str | Path, image_size: int = 224, train: bool = False) -> datasets.ImageFolder:
    dataset = datasets.ImageFolder(str(root), transform=image_transforms(image_size=image_size, train=train))
    expected = {name: index for index, name in enumerate(CLASS_NAMES)}
    if dataset.class_to_idx != expected:
        raise ValueError(
            f"Dataset folders must be exactly {list(CLASS_NAMES)} with labels {expected}; "
            f"got {dataset.class_to_idx}."
        )
    return dataset


def make_loader(
    root: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    train: bool = False,
    num_workers: int = 2,
) -> DataLoader:
    dataset = make_dataset(root=root, image_size=image_size, train=train)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
    )

