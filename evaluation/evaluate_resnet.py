
import os
import sys
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "raw", "test")
MODEL_PATH = os.path.join(PROJECT_ROOT, "saved_models", "best_resnet18.pth")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 4

DEVICE = torch.device("cpu")

# --------------------------------------------------
# 2. IMPORT RESNET MODEL
# --------------------------------------------------

sys.path.append(PROJECT_ROOT)

from models.resnet import ResNet18

# --------------------------------------------------
# 3. LOAD TEST DATASET
# --------------------------------------------------

print("=" * 60)
print("RESNET18 MODEL EVALUATION")
print("=" * 60)

print("\nLoading test dataset...")

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(
    root=TEST_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = test_dataset.classes
num_classes = len(class_names)

print("Number of classes:", num_classes)
print("Testing images:", len(test_dataset))

# --------------------------------------------------
# 4. LOAD TRAINED RESNET MODEL
# --------------------------------------------------

print("\nLoading trained ResNet18 model...")

model = ResNet18(
    num_classes=num_classes,
    pretrained=False
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

# --------------------------------------------------
# 5. MODEL PREDICTIONS
# --------------------------------------------------

print("\nEvaluating model...")

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("Evaluation completed!")

# --------------------------------------------------
# 6. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 60)
print("RESNET18 TEST PERFORMANCE")
print("=" * 60)

print(f"Test Accuracy : {accuracy * 100:.2f}%")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1 Score      : {f1:.4f}")

# --------------------------------------------------
# 7. CLASSIFICATION REPORT
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0
)

print(report)

report_dict = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report_dict).transpose()

report_path = os.path.join(
    OUTPUT_DIR,
    "resnet_classification_report.csv"
)

report_df.to_csv(report_path)

print("Classification report saved:", report_path)

# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

plt.figure(figsize=(24, 20))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    cbar=True
)

plt.title("ResNet18 Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)

plt.tight_layout()

cm_path = os.path.join(
    OUTPUT_DIR,
    "resnet_confusion_matrix.png"
)

plt.savefig(cm_path, dpi=300)
plt.close()

print("Confusion matrix saved:", cm_path)

# --------------------------------------------------
# 9. SAVE SUMMARY METRICS
# --------------------------------------------------

metrics = {
    "Model": ["ResNet18"],
    "Test Accuracy": [accuracy * 100],
    "Precision": [precision],
    "Recall": [recall],
    "F1 Score": [f1]
}

metrics_df = pd.DataFrame(metrics)

metrics_path = os.path.join(
    OUTPUT_DIR,
    "resnet_evaluation_metrics.csv"
)

metrics_df.to_csv(metrics_path, index=False)

print("\nEvaluation metrics saved:", metrics_path)

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("RESNET18 EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Precision:     {precision:.4f}")
print(f"Recall:        {recall:.4f}")
print(f"F1 Score:      {f1:.4f}")

print("\nGenerated Files:")
print("- outputs/resnet_classification_report.csv")
print("- outputs/resnet_confusion_matrix.png")
print("- outputs/resnet_evaluation_metrics.csv")

print("\n" + "=" * 60)
