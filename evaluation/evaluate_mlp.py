
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data.data_loader import get_dataloaders
from models.mlp import ImprovedMLP


PROJECT_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_PATH / "saved_models" / "best_improved_mlp.pth"
OUTPUT_PATH = PROJECT_PATH / "outputs"

DEVICE = torch.device("cpu")


def evaluate():

    _, _, test_loader, class_names = get_dataloaders(
        image_size=64,
        batch_size=8
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = ImprovedMLP(
        num_classes=len(class_names),
        image_size=64
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    print("=" * 50)
    print("IMPROVED MLP TEST EVALUATION")
    print("=" * 50)

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:\n")

    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    ))

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names)))
    )

    plt.figure(figsize=(24, 20))

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("Improved MLP Confusion Matrix")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()

    plt.savefig(OUTPUT_PATH / "improved_mlp_confusion_matrix.png")
    plt.close()

    print("\nConfusion matrix saved successfully.")


if __name__ == "__main__":
    evaluate()
