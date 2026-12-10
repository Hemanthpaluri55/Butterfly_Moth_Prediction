
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from models.lstm import CNNLSTM
from data.data_loader import get_dataloaders


# ---------------- CONFIGURATION ----------------

DEVICE = torch.device("cpu")
BATCH_SIZE = 4
IMAGE_SIZE = 224
NUM_WORKERS = 0

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "saved_models", "best_lstm.pth"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.set_num_threads(4)


# ---------------- LOAD DATASET ----------------

print("Loading test dataset...")

train_loader, valid_loader, test_loader, class_names = (
    get_dataloaders(
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )
)

num_classes = len(class_names)

print("Test images:", len(test_loader.dataset))
print("Number of classes:", num_classes)


# ---------------- LOAD MODEL ----------------

print("\nLoading trained CNN-LSTM model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = CNNLSTM(
    num_classes=num_classes,
    hidden_size=checkpoint["hidden_size"],
    num_layers=checkpoint["num_layers"],
    pretrained=False
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")


# ---------------- EVALUATE MODEL ----------------

all_labels = []
all_predictions = []

print("\nEvaluating test dataset...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())


# ---------------- CALCULATE METRICS ----------------

accuracy = accuracy_score(all_labels, all_predictions)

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


print("\nCNN-LSTM TEST RESULTS")
print("----------------------------------")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-Score: {f1:.4f}")

correct = sum(
    p == t for p, t in zip(all_predictions, all_labels)
)

print(f"Correct Predictions: {correct}/{len(all_labels)}")


# ---------------- CLASSIFICATION REPORT ----------------

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    os.path.join(OUTPUT_DIR, "lstm_classification_report.csv")
)

print("\nClassification report saved.")


# ---------------- CONFUSION MATRIX ----------------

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
    yticklabels=class_names
)

plt.title("CNN-LSTM Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.xticks(rotation=90, fontsize=6)
plt.yticks(rotation=0, fontsize=6)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "lstm_confusion_matrix.png"),
    dpi=300
)

plt.close()

print("Confusion matrix saved.")


# ---------------- SAVE EVALUATION METRICS ----------------

metrics_df = pd.DataFrame([{
    "Model": "CNN-LSTM",
    "Test Accuracy": accuracy * 100,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1 Score": f1
}])

metrics_df.to_csv(
    os.path.join(OUTPUT_DIR, "lstm_evaluation_metrics.csv"),
    index=False
)

print("Evaluation metrics saved.")

print("\nCNN-LSTM EVALUATION COMPLETED!")
