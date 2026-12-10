
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

from models.lstm import CNNLSTM
from data.data_loader import get_dataloaders


# ---------------- CONFIGURATION ----------------

DEVICE = torch.device("cpu")

BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.001
IMAGE_SIZE = 224
NUM_WORKERS = 0

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "saved_models", "best_lstm.pth"
)

HISTORY_PATH = os.path.join(
    BASE_DIR, "outputs", "lstm_training_history.csv"
)

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

torch.set_num_threads(4)


# ---------------- DATA LOADERS ----------------

print("Loading dataset...")

train_loader, valid_loader, test_loader, class_names = (
    get_dataloaders(
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )
)

num_classes = len(class_names)

print("Number of classes:", num_classes)
print("Training images:", len(train_loader.dataset))
print("Validation images:", len(valid_loader.dataset))


# ---------------- MODEL ----------------

model = CNNLSTM(
    num_classes=num_classes,
    hidden_size=256,
    num_layers=1,
    pretrained=True
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

best_val_accuracy = 0.0

history = {
    "epoch": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}


# ---------------- TRAINING FUNCTION ----------------

def train_one_epoch():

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

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ---------------- VALIDATION FUNCTION ----------------

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = running_loss / total
    val_accuracy = 100 * correct / total

    return val_loss, val_accuracy


# ---------------- TRAINING LOOP ----------------

print("\nStarting LSTM Training...")
print("----------------------------------")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    history["epoch"].append(epoch + 1)
    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    # Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "hidden_size": 256,
                "num_layers": 1,
                "best_val_accuracy": best_val_accuracy
            },
            MODEL_PATH
        )

        print("Best model checkpoint saved!")


# ---------------- SAVE HISTORY ----------------

history_df = pd.DataFrame(history)

history_df.to_csv(HISTORY_PATH, index=False)


# ---------------- TRAINING GRAPHS ----------------

plt.figure(figsize=(10, 5))

plt.plot(
    history["epoch"],
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    history["epoch"],
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LSTM Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(BASE_DIR, "outputs", "lstm_loss.png")
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(
    history["epoch"],
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["epoch"],
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("LSTM Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(BASE_DIR, "outputs", "lstm_accuracy.png")
)

plt.close()


# ---------------- FINAL SUMMARY ----------------

print("\nLSTM TRAINING COMPLETED")
print("----------------------------------")
print("Best Validation Accuracy:",
      f"{best_val_accuracy:.2f}%")

print("Model saved at:", MODEL_PATH)
print("History saved at:", HISTORY_PATH)
print("Training graphs saved in outputs/")
