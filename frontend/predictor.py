
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.mlp import MLP, ImprovedMLP
from models.cnn import CNN

DEVICE = torch.device("cpu")
IMAGE_SIZE = 64

MODEL_PATHS = {
    "Basic MLP": PROJECT_ROOT / "saved_models" / "best_mlp.pth",
    "Improved MLP": PROJECT_ROOT / "saved_models" / "best_improved_mlp.pth",
    "CNN": PROJECT_ROOT / "saved_models" / "best_cnn.pth"
}

MODEL_CLASSES = {
    "Basic MLP": MLP,
    "Improved MLP": ImprovedMLP,
    "CNN": CNN
}

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

dataset = datasets.ImageFolder(PROJECT_ROOT / "dataset" / "raw" / "train")
CLASS_NAMES = dataset.classes



def load_model(model_name):
    model_class = MODEL_CLASSES[model_name]

    if model_name in ["Basic MLP", "Improved MLP"]:
        model = model_class(
            num_classes=len(CLASS_NAMES),
            image_size=IMAGE_SIZE
        )
    else:
        model = model_class(num_classes=len(CLASS_NAMES))

    checkpoint = torch.load(
        MODEL_PATHS[model_name],
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


def predict_image(image, model_name):
    model = load_model(model_name)

    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(probabilities, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities, k=5, dim=1
    )

    results = [
        {
            "species": CLASS_NAMES[index.item()],
            "confidence": probability.item() * 100
        }
        for probability, index in zip(
            top_probabilities[0], top_indices[0]
        )
    ]

    return {
        "prediction": CLASS_NAMES[predicted_index.item()],
        "confidence": confidence.item() * 100,
        "top_predictions": results
    }
