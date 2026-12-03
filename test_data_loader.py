
import torch

from data.data_loader import get_dataloaders

train_loader, valid_loader, test_loader, class_names = get_dataloaders(
    image_size=128,
    batch_size=4
)

images, labels = next(iter(train_loader))

print("=" * 45)
print("REUSABLE DATA LOADER TEST")
print("=" * 45)

print("Number of species:", len(class_names))
print("Training images:", len(train_loader.dataset))
print("Validation images:", len(valid_loader.dataset))
print("Testing images:", len(test_loader.dataset))

print("\nImage batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print("\nSample labels:", labels.tolist())
print("Sample species:", [class_names[i] for i in labels.tolist()])

print("\nData type:", images.dtype)
print("Device:", images.device)

print("\nData loader working successfully!")
