from pathlib import Path
import gc
import importlib
import inspect
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEVICE = torch.device("cpu")
CLASS_NAMES = datasets.ImageFolder(PROJECT_ROOT / "dataset" / "raw" / "train").classes

MODEL_CONFIG = {
    "Improved MLP": {
        "module": "models.mlp", "class": "ImprovedMLP",
        "checkpoint": "best_improved_mlp.pth", "image_size": 64,
        "accuracy": 24.20, "precision": 0.2400, "recall": 0.2400, "f1": 0.2200,
        "family": "MLP",
    },
    "CNN": {
        "module": "models.cnn", "class": "CNN",
        "checkpoint": "best_cnn.pth", "image_size": 64,
        "accuracy": 62.60, "precision": 0.6400, "recall": 0.6300, "f1": 0.6000,
        "family": "CNN",
    },
    "ResNet18": {
        "module": "models.resnet", "class": "ResNet18",
        "checkpoint": "best_resnet18.pth", "image_size": 224,
        "accuracy": 96.40, "precision": 0.9706, "recall": 0.9640, "f1": 0.9631,
        "family": "Transfer learning",
    },
    "EfficientNet-B0": {
        "module": "models.efficientnet", "class": "EfficientNetB0",
        "checkpoint": "best_efficientnet_b0.pth", "image_size": 224,
        "accuracy": 96.00, "precision": 0.9661, "recall": 0.9600, "f1": 0.9591,
        "family": "Transfer learning",
    },
    "CNN-RNN": {
        "module": "models.rnn", "class": None,
        "checkpoint": "best_rnn.pth", "image_size": 224,
        "accuracy": 74.20, "precision": 0.7757, "recall": 0.7420, "f1": 0.7254,
        "family": "RNN",
    },
    "CNN-LSTM": {
        "module": "models.lstm", "class": None,
        "checkpoint": "best_lstm.pth", "image_size": 224,
        "accuracy": 85.40, "precision": 0.8798, "recall": 0.8540, "f1": 0.8497,
        "family": "LSTM",
    },
    "CNN-GRU": {
        "module": "models.gru", "class": None,
        "checkpoint": "best_gru.pth", "image_size": 224,
        "accuracy": 83.60, "precision": 0.8565, "recall": 0.8360, "f1": 0.8304,
        "family": "GRU",
    },
    "Basic MLP": {
        "module": "models.mlp", "class": "MLP",
        "checkpoint": "best_mlp.pth", "image_size": 64,
        "accuracy": None, "precision": None, "recall": None, "f1": None,
        "family": "Baseline MLP",
    },
}

# Keep only one heavyweight network in memory at a time.
_ACTIVE_MODEL_NAME = None
_ACTIVE_MODEL = None


def _find_recurrent_class(module, token):
    """Find the recurrent model class without assuming its exact class spelling."""
    candidates = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, nn.Module) and obj is not nn.Module and token.lower() in name.lower():
            if obj.__module__ == module.__name__:
                candidates.append((name, obj))
    if not candidates:
        raise ImportError(
            f"Could not find a PyTorch model class containing '{token}' "
            f"in {module.__name__}. Check the class name in that model file."
        )
    # Prefer the shortest matching class name (usually the main model class).
    return sorted(candidates, key=lambda item: (len(item[0]), item[0]))[0][1]


def _build_model(model_name):
    config = MODEL_CONFIG[model_name]
    module = importlib.import_module(config["module"])
    model_class = config["class"]

    if model_class is None:
        token = {"CNN-RNN": "RNN", "CNN-LSTM": "LSTM", "CNN-GRU": "GRU"}[model_name]
        model_class = _find_recurrent_class(module, token)
    else:
        model_class = getattr(module, model_class)

    common = {"num_classes": len(CLASS_NAMES)}
    if model_name in ("Basic MLP", "Improved MLP"):
        model = model_class(**common, image_size=64)
    elif model_name in ("CNN-RNN", "CNN-LSTM", "CNN-GRU"):
        model = model_class(**common, hidden_size=256, num_layers=1, pretrained=False)
    elif model_name in ("ResNet18", "EfficientNet-B0"):
        model = model_class(**common, pretrained=False)
    else:
        model = model_class(**common)
    return model


def _load_checkpoint(path):
    # Checkpoints are local files created by this project.
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        # Some training checkpoints contain Python metadata as well as tensors.
        return torch.load(path, map_location=DEVICE, weights_only=False)


def load_model(model_name):
    """Load the selected model on CPU, releasing the previous model first."""
    global _ACTIVE_MODEL_NAME, _ACTIVE_MODEL

    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unknown model: {model_name}")

    if _ACTIVE_MODEL is not None and _ACTIVE_MODEL_NAME == model_name:
        return _ACTIVE_MODEL

    if _ACTIVE_MODEL is not None:
        del _ACTIVE_MODEL
        _ACTIVE_MODEL = None
        _ACTIVE_MODEL_NAME = None
        gc.collect()

    config = MODEL_CONFIG[model_name]
    checkpoint_path = PROJECT_ROOT / "saved_models" / config["checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Make sure this model has been trained and its checkpoint is in saved_models/."
        )

    model = _build_model(model_name)
    checkpoint = _load_checkpoint(checkpoint_path)

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    else:
        state_dict = checkpoint

    # Accommodate DataParallel checkpoints.
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    _ACTIVE_MODEL = model
    _ACTIVE_MODEL_NAME = model_name
    return model


def predict_image(image, model_name):
    config = MODEL_CONFIG[model_name]
    image_size = config["image_size"]
    image_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    model = load_model(model_name)
    image_tensor = image.convert("RGB")
    image_tensor = image_transform(image_tensor).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)
        top_probabilities, top_indices = torch.topk(
            probabilities, k=min(5, probabilities.shape[1]), dim=1
        )

    results = [
        {
            "species": CLASS_NAMES[index.item()],
            "confidence": float(probability.item() * 100),
        }
        for probability, index in zip(top_probabilities[0], top_indices[0])
    ]

    return {
        "prediction": CLASS_NAMES[top_indices[0][0].item()],
        "confidence": float(top_probabilities[0][0].item() * 100),
        "top_predictions": results,
        "model": model_name,
    }
