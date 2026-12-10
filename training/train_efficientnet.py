
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from models.efficientnet import EfficientNetB0

DEVICE = torch.device("cpu")

IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_WORKERS = 0
CPU_THREADS = 4

STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 12
PATIENCE = 4

HEAD_LR = 0.001
FINE_TUNE_LR = 0.0001
FINE_TUNE_HEAD_LR = 0.0005
WEIGHT_DECAY = 0.0001

LABEL_SMOOTHING = 0.05

TRAIN_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw", "train")
VALID_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw", "valid")
TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw", "test")

MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "best_efficientnet_b0.pth"
)

LATEST_CHECKPOINT_PATH = os.path.join(
    MODEL_DIR, "latest_efficientnet_b0.pth"
)

HISTORY_PATH = os.path.join(
    OUTPUT_DIR, "efficientnet_training_history.csv"
)

# Set CPU thread count
torch.set_num_threads(CPU_THREADS)

# ==========================================================
# 2. DATA AUGMENTATION AND DATA LOADERS
# ==========================================================

def get_efficientnet_dataloaders():

    print("\nPreparing datasets with augmentation...")

    train_transform = transforms.Compose([

        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.85, 1.0)
        ),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(degrees=10),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
            hue=0.03
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    evaluation_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    valid_dataset = datasets.ImageFolder(
        VALID_DIR,
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=evaluation_transform
    )

    # Ensure identical class ordering across splits
    assert train_dataset.classes == valid_dataset.classes, (
        "Training and validation class ordering differs!"
    )

    assert train_dataset.classes == test_dataset.classes, (
        "Training and test class ordering differs!"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    print("Number of classes:", len(train_dataset.classes))
    print("Training images:", len(train_dataset))
    print("Validation images:", len(valid_dataset))
    print("Testing images:", len(test_dataset))

    return train_loader, valid_loader, test_loader, train_dataset.classes


# ==========================================================
# 3. TRAINING FUNCTION
# ==========================================================

def train_one_epoch(model, loader, criterion, optimizer, stage):

    model.train()

    # Freeze BatchNorm statistics in frozen feature blocks
    if stage == 1:

        model.network.features.eval()

    else:

        model.network.features[:-1].eval()
        model.network.features[-1].train()

    model.network.classifier.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    return (
        running_loss / total,
        100.0 * correct / total
    )


# ==========================================================
# 4. VALIDATION FUNCTION
# ==========================================================

def validate(model, loader, criterion):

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

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    return (
        running_loss / total,
        100.0 * correct / total
    )


# ==========================================================
# 5. ATOMIC CHECKPOINT SAVING
# ==========================================================

def atomic_save(data, path):

    temporary_path = path + ".tmp"

    torch.save(data, temporary_path)

    os.replace(temporary_path, path)


def save_best_model(model, class_names, accuracy, stage, epoch):

    checkpoint = {

        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "num_classes": len(class_names),
        "best_val_accuracy": accuracy,
        "stage": stage,
        "epoch": epoch
    }

    atomic_save(checkpoint, BEST_MODEL_PATH)

    print("Best model checkpoint saved!")


def save_latest_checkpoint(
    model,
    optimizer,
    stage,
    epoch_in_stage,
    best_accuracy,
    patience_counter,
    history,
    class_names
):

    checkpoint = {

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "stage": stage,

        "epoch_in_stage": epoch_in_stage,

        "best_val_accuracy": best_accuracy,

        "patience_counter": patience_counter,

        "history": history,

        "class_names": class_names,

        "image_size": IMAGE_SIZE,

        "num_classes": len(class_names)
    }

    atomic_save(checkpoint, LATEST_CHECKPOINT_PATH)


# ==========================================================
# 6. PLOT TRAINING HISTORY
# ==========================================================

def save_training_plots(history):

    if not history:
        return

    df = pd.DataFrame(history)

    df.to_csv(HISTORY_PATH, index=False)

    # Loss graph
    plt.figure(figsize=(10, 5))

    plt.plot(df["train_loss"], label="Training Loss")
    plt.plot(df["val_loss"], label="Validation Loss")

    plt.title("EfficientNet-B0 Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "efficientnet_loss.png"),
        dpi=200
    )

    plt.close()

    # Accuracy graph
    plt.figure(figsize=(10, 5))

    plt.plot(df["train_accuracy"], label="Training Accuracy")
    plt.plot(df["val_accuracy"], label="Validation Accuracy")

    plt.title("EfficientNet-B0 Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "efficientnet_accuracy.png"),
        dpi=200
    )

    plt.close()


# ==========================================================
# 7. MAIN TRAINING PROCESS
# ==========================================================

def main():

    print("=" * 60)
    print("EFFICIENTNET-B0 TRANSFER LEARNING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Image Size:", IMAGE_SIZE)
    print("Batch Size:", BATCH_SIZE)
    print("CPU Threads:", CPU_THREADS)

    train_loader, valid_loader, test_loader, class_names = (
        get_efficientnet_dataloaders()
    )

    num_classes = len(class_names)

    # ------------------------------------------------------
    # Load pretrained EfficientNet
    # ------------------------------------------------------

    print("\nLoading ImageNet pretrained EfficientNet-B0...")
    print("First execution may download pretrained weights.")

    model = EfficientNetB0(
        num_classes=num_classes,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    history = []
    best_accuracy = 0.0
    patience_counter = 0

    start_stage = 1
    start_epoch = 0
    resume_optimizer_state = None

    # ------------------------------------------------------
    # Resume existing training if requested
    # ------------------------------------------------------

    if os.path.exists(LATEST_CHECKPOINT_PATH):

        print("\nExisting training checkpoint found.")

        resume_choice = input(
            "Resume previous training? (y/n): "
        ).strip().lower()

        if resume_choice == "y":

            checkpoint = torch.load(
                LATEST_CHECKPOINT_PATH,
                map_location=DEVICE,
                weights_only=False
            )

            if checkpoint["class_names"] != class_names:

                raise ValueError(
                    "Checkpoint class names do not match dataset!"
                )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            start_stage = checkpoint["stage"]
            start_epoch = checkpoint["epoch_in_stage"]

            best_accuracy = checkpoint["best_val_accuracy"]
            patience_counter = checkpoint["patience_counter"]

            history = checkpoint["history"]

            resume_optimizer_state = checkpoint[
                "optimizer_state_dict"
            ]

            print("Training checkpoint restored!")
            print("Resuming Stage:", start_stage)
            print("Last completed epoch:", start_epoch)

        else:

            print("Starting a fresh training run.")

    # ------------------------------------------------------
    # Fresh run resets previous best checkpoint and history
    # ------------------------------------------------------

    if not history:

        best_accuracy = 0.0
        patience_counter = 0

        if os.path.exists(BEST_MODEL_PATH):
            os.remove(BEST_MODEL_PATH)

        if os.path.exists(HISTORY_PATH):
            os.remove(HISTORY_PATH)

    # ======================================================
    # STAGE 1: CLASSIFIER TRAINING
    # ======================================================

    if start_stage == 1:

        print("\n" + "=" * 60)
        print("STAGE 1 - CLASSIFIER TRAINING")
        print("=" * 60)

        optimizer = optim.AdamW(
            model.network.classifier.parameters(),
            lr=HEAD_LR,
            weight_decay=WEIGHT_DECAY
        )

        if resume_optimizer_state is not None:

            optimizer.load_state_dict(
                resume_optimizer_state
            )

        for epoch in range(start_epoch, STAGE1_EPOCHS):

            print(
                f"\nEpoch [{epoch + 1}/{STAGE1_EPOCHS}] | Stage 1"
            )

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                stage=1
            )

            val_loss, val_accuracy = validate(
                model,
                valid_loader,
                criterion
            )

            print(
                f"Training Loss: {train_loss:.4f} | "
                f"Training Accuracy: {train_accuracy:.2f}%"
            )

            print(
                f"Validation Loss: {val_loss:.4f} | "
                f"Validation Accuracy: {val_accuracy:.2f}%"
            )

            history.append({

                "stage": "Stage 1",
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy

            })

            if val_accuracy > best_accuracy:

                best_accuracy = val_accuracy

                save_best_model(
                    model,
                    class_names,
                    best_accuracy,
                    "Stage 1",
                    epoch + 1
                )

            save_latest_checkpoint(
                model,
                optimizer,
                stage=1,
                epoch_in_stage=epoch + 1,
                best_accuracy=best_accuracy,
                patience_counter=0,
                history=history,
                class_names=class_names
            )

            save_training_plots(history)

            print(
                f"Best validation accuracy: {best_accuracy:.2f}%"
            )

        # Stage 1 finished. Stage 2 starts with a fresh optimizer.
        start_stage = 2
        start_epoch = 0
        resume_optimizer_state = None
        patience_counter = 0

    # ======================================================
    # STAGE 2: FINE-TUNING
    # ======================================================

    if start_stage == 2:

        print("\n" + "=" * 60)
        print("STAGE 2 - EFFICIENTNET FINE-TUNING")
        print("=" * 60)

        model.unfreeze_last_block()

        optimizer = optim.AdamW(
            [
                {
                    "params": model.network.features[-1].parameters(),
                    "lr": FINE_TUNE_LR
                },
                {
                    "params": model.network.classifier.parameters(),
                    "lr": FINE_TUNE_HEAD_LR
                }
            ],
            weight_decay=WEIGHT_DECAY
        )

        if resume_optimizer_state is not None:

            optimizer.load_state_dict(
                resume_optimizer_state
            )

        for epoch in range(start_epoch, STAGE2_EPOCHS):

            print(
                f"\nEpoch [{epoch + 1}/{STAGE2_EPOCHS}] | Stage 2"
            )

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                stage=2
            )

            val_loss, val_accuracy = validate(
                model,
                valid_loader,
                criterion
            )

            print(
                f"Training Loss: {train_loss:.4f} | "
                f"Training Accuracy: {train_accuracy:.2f}%"
            )

            print(
                f"Validation Loss: {val_loss:.4f} | "
                f"Validation Accuracy: {val_accuracy:.2f}%"
            )

            history.append({

                "stage": "Stage 2",
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy

            })

            if val_accuracy > best_accuracy:

                best_accuracy = val_accuracy
                patience_counter = 0

                save_best_model(
                    model,
                    class_names,
                    best_accuracy,
                    "Stage 2",
                    epoch + 1
                )

            else:

                patience_counter += 1

            # Save the latest completed epoch
            save_latest_checkpoint(
                model,
                optimizer,
                stage=2,
                epoch_in_stage=epoch + 1,
                best_accuracy=best_accuracy,
                patience_counter=patience_counter,
                history=history,
                class_names=class_names
            )

            save_training_plots(history)

            print(
                f"Best validation accuracy: {best_accuracy:.2f}%"
            )

            if patience_counter >= PATIENCE:

                print("\nEarly stopping triggered.")
                break

    # ======================================================
    # FINAL SUMMARY
    # ======================================================

    save_training_plots(history)

    print("\n" + "=" * 60)
    print("EFFICIENTNET-B0 TRAINING COMPLETED")
    print("=" * 60)

    print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
    print("Best Model:", BEST_MODEL_PATH)
    print("Latest Checkpoint:", LATEST_CHECKPOINT_PATH)
    print("Training History:", HISTORY_PATH)

    print("\nTraining graphs saved successfully.")


# ==========================================================
# 8. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\nTraining interrupted by user.")

        print(
            "The latest completed epoch checkpoint is preserved."
        )

        print(
            "Run the script again and choose 'y' to resume."
        )

    except Exception as error:

        print("\nTraining failed:")
        print(error)

        raise
