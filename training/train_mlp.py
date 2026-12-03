
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from data.data_loader import get_dataloaders
from models.mlp import MLP


PROJECT_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_PATH / "saved_models"
OUTPUT_PATH = PROJECT_PATH / "outputs"

MODEL_PATH.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)

IMAGE_SIZE = 64
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")


def train():

    train_loader, valid_loader, test_loader, class_names = get_dataloaders(
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    model = MLP(
        num_classes=len(class_names),
        image_size=IMAGE_SIZE
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = 0.0

    train_losses = []
    valid_losses = []
    train_accuracies = []
    valid_accuracies = []

    print("MLP TRAINING STARTED")
    print("Device:", DEVICE)
    print("Number of classes:", len(class_names))
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(valid_loader.dataset))

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_train_loss = running_loss / total
        epoch_train_accuracy = 100 * correct / total

        model.eval()

        valid_loss = 0.0
        valid_correct = 0
        valid_total = 0

        with torch.no_grad():

            for images, labels in valid_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                valid_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)
                valid_correct += (predictions == labels).sum().item()
                valid_total += labels.size(0)

        epoch_valid_loss = valid_loss / valid_total
        epoch_valid_accuracy = 100 * valid_correct / valid_total

        train_losses.append(epoch_train_loss)
        valid_losses.append(epoch_valid_loss)

        train_accuracies.append(epoch_train_accuracy)
        valid_accuracies.append(epoch_valid_accuracy)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Training Loss: {epoch_train_loss:.4f}")
        print(f"Training Accuracy: {epoch_train_accuracy:.2f}%")
        print(f"Validation Loss: {epoch_valid_loss:.4f}")
        print(f"Validation Accuracy: {epoch_valid_accuracy:.2f}%")

        if epoch_valid_accuracy > best_accuracy:

            best_accuracy = epoch_valid_accuracy

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": IMAGE_SIZE,
                "num_classes": len(class_names)
            }, MODEL_PATH / "best_mlp.pth")

            print("Best model saved!")

    print("\nTRAINING COMPLETED")
    print(f"Best Validation Accuracy: {best_accuracy:.2f}%")

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(valid_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MLP Training and Validation Loss")
    plt.legend()
    plt.savefig(OUTPUT_PATH / "mlp_loss.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(train_accuracies, label="Training Accuracy")
    plt.plot(valid_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("MLP Training and Validation Accuracy")
    plt.legend()
    plt.savefig(OUTPUT_PATH / "mlp_accuracy.png")
    plt.close()

    print("Training graphs saved in outputs folder.")


if __name__ == "__main__":
    train()
