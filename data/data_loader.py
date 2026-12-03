
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset" / "raw"

BATCH_SIZE = 8
IMAGE_SIZE = 224
NUM_WORKERS = 0

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_transforms(image_size=IMAGE_SIZE):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    return train_transform, evaluation_transform


def get_dataloaders(
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS
):

    train_transform, evaluation_transform = get_transforms(image_size)

    train_dataset = datasets.ImageFolder(
        DATASET_PATH / "train",
        transform=train_transform
    )

    valid_dataset = datasets.ImageFolder(
        DATASET_PATH / "valid",
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        DATASET_PATH / "test",
        transform=evaluation_transform
    )

    class_names = train_dataset.classes

    if valid_dataset.classes != class_names:
        raise ValueError("Validation classes do not match training classes.")

    if test_dataset.classes != class_names:
        raise ValueError("Test classes do not match training classes.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    return train_loader, valid_loader, test_loader, class_names
