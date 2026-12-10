
from pathlib import Path
import copy
import csv

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from models.resnet import ResNet18
from data.data_loader import get_dataloaders


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAVE_DIR = PROJECT_ROOT / "saved_models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SAVE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")

IMAGE_SIZE = 224
BATCH_SIZE = 4

STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 10

HEAD_LR = 0.001
BACKBONE_LR = 0.00005
FINETUNE_HEAD_LR = 0.0005

WEIGHT_DECAY = 0.0001
PATIENCE = 4

BEST_MODEL_PATH = SAVE_DIR / "best_resnet18.pth"


# ==================================================
# CPU CONFIGURATION
# ==================================================

torch.set_num_threads(4)

print("=" * 55)
print("RESNET18 TRANSFER LEARNING")
print("=" * 55)

print("Device:", DEVICE)
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)


# ==================================================
# LOAD DATASET
# ==================================================

print("\nLoading dataset...")

train_loader, valid_loader, test_loader, class_names = get_dataloaders(
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    num_workers=0
)

NUM_CLASSES = len(class_names)

print("Number of classes:", NUM_CLASSES)
print("Training images:", len(train_loader.dataset))
print("Validation images:", len(valid_loader.dataset))
print("Testing images:", len(test_loader.dataset))


# ==================================================
# LOAD PRETRAINED MODEL
# ==================================================

print("\nLoading ImageNet pretrained ResNet18...")

model = ResNet18(
    num_classes=NUM_CLASSES,
    pretrained=True
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()


# ==================================================
# TRAINING HISTORY
# ==================================================

history = {
    "epoch": [],
    "stage": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_val_accuracy = -1.0
best_state_dict = None
epochs_without_improvement = 0


# ==================================================
# TRAINING FUNCTION
# ==================================================

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    # Keep frozen backbone BatchNorm statistics unchanged
    if not model.network.conv1.weight.requires_grad:
        model.network.eval()
        model.network.fc.train()

    else:
        model.network.train()

        for layer in [
            model.network.conv1,
            model.network.bn1,
            model.network.layer1,
            model.network.layer2,
            model.network.layer3
        ]:
            layer.eval()

        model.network.layer4.train()
        model.network.fc.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ==================================================
# VALIDATION FUNCTION
# ==================================================

def validate_model(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_loss = running_loss / total
    val_accuracy = 100.0 * correct / total

    return val_loss, val_accuracy


# ==================================================
# CHECKPOINT FUNCTION
# ==================================================

def save_checkpoint(model, accuracy, epoch, stage):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "best_val_accuracy": accuracy,
        "epoch": epoch,
        "stage": stage
    }

    torch.save(checkpoint, BEST_MODEL_PATH)


# ==================================================
# RUN TRAINING STAGE
# ==================================================

def run_stage(
    stage_name,
    epochs,
    optimizer,
    scheduler,
    stage_number
):

    global best_val_accuracy
    global best_state_dict
    global epochs_without_improvement

    print("\n" + "=" * 55)
    print(stage_name)
    print("=" * 55)

    for epoch in range(epochs):

        epoch_number = len(history["epoch"]) + 1

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        val_loss, val_accuracy = validate_model(
            model,
            valid_loader,
            criterion
        )

        scheduler.step(val_loss)

        print(
            f"\nEpoch [{epoch + 1}/{epochs}] "
            f"| Stage {stage_number}"
        )

        print(
            f"Training Loss: {train_loss:.4f} "
            f"| Training Accuracy: {train_accuracy:.2f}%"
        )

        print(
            f"Validation Loss: {val_loss:.4f} "
            f"| Validation Accuracy: {val_accuracy:.2f}%"
        )

        history["epoch"].append(epoch_number)
        history["stage"].append(stage_number)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        # Save best model using validation accuracy
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_state_dict = copy.deepcopy(
                model.state_dict()
            )

            save_checkpoint(
                model,
                best_val_accuracy,
                epoch_number,
                stage_number
            )

            epochs_without_improvement = 0

            print("Best model checkpoint saved!")

        else:

            epochs_without_improvement += 1

        print(
            "Best validation accuracy:",
            f"{best_val_accuracy:.2f}%"
        )

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping triggered.")

            return False

    return True


# ==================================================
# STAGE 1: TRAIN CLASSIFICATION HEAD
# ==================================================

print("\nStage 1: Training classification head")

optimizer = optim.AdamW(
    model.network.fc.parameters(),
    lr=HEAD_LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

run_stage(
    stage_name="STAGE 1 - CLASSIFIER TRAINING",
    epochs=STAGE1_EPOCHS,
    optimizer=optimizer,
    scheduler=scheduler,
    stage_number=1
)


# ==================================================
# STAGE 2: FINE-TUNE LAYER4
# ==================================================

print("\nStage 2: Fine-tuning ResNet layer4")

model.unfreeze_layer4()

optimizer = optim.AdamW(
    [
        {
            "params": model.network.layer4.parameters(),
            "lr": BACKBONE_LR
        },
        {
            "params": model.network.fc.parameters(),
            "lr": FINETUNE_HEAD_LR
        }
    ],
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

run_stage(
    stage_name="STAGE 2 - RESNET FINE-TUNING",
    epochs=STAGE2_EPOCHS,
    optimizer=optimizer,
    scheduler=scheduler,
    stage_number=2
)


# ==================================================
# RESTORE BEST MODEL
# ==================================================

if best_state_dict is None:

    raise RuntimeError("Training did not produce a valid checkpoint.")

model.load_state_dict(best_state_dict)
model.eval()


# ==================================================
# SAVE TRAINING HISTORY
# ==================================================

history_path = OUTPUT_DIR / "resnet_training_history.csv"

with open(
    history_path,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(history.keys())

    writer.writerows(
        zip(*history.values())
    )


# ==================================================
# PLOT TRAINING AND VALIDATION LOSS
# ==================================================

plt.figure(figsize=(9, 5))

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

plt.title("ResNet18 Training and Validation Loss")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "resnet_loss.png",
    dpi=300
)

plt.close()


# ==================================================
# PLOT TRAINING AND VALIDATION ACCURACY
# ==================================================

plt.figure(figsize=(9, 5))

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

plt.title("ResNet18 Training and Validation Accuracy")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "resnet_accuracy.png",
    dpi=300
)

plt.close()


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("RESNET18 TRAINING COMPLETED")
print("=" * 55)

print("Best Validation Accuracy:", f"{best_val_accuracy:.2f}%")
print("Best Model:", BEST_MODEL_PATH)
print("Training History:", history_path)

print("Loss Graph:", OUTPUT_DIR / "resnet_loss.png")
print("Accuracy Graph:", OUTPUT_DIR / "resnet_accuracy.png")
