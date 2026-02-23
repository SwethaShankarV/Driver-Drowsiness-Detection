"""
CNN classifier for eye state (open/closed; optionally yawn) using transfer learning.
Wraps torchvision MobileNet V2 or ResNet18 with a new classification head.
"""

import torch
import torch.nn as nn
from torchvision import models


def get_model(
    model_name: str = "mobilenet_v2",
    num_classes: int = 2,
    pretrained: bool = True,
):
    """
    Factory: returns a model with the correct backbone and head.
    model_name: 'mobilenet_v2' or 'resnet18'
    num_classes: 2 for open/closed, 3 if yawn is included.
    """
    if model_name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
        return backbone

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        return backbone

    raise ValueError(f"Unknown model: {model_name}. Use 'mobilenet_v2' or 'resnet18'.")


def load_checkpoint(path: str, model_name: str = "mobilenet_v2", num_classes: int = 2, device=None):
    """Load model from checkpoint; infers num_classes and classes from checkpoint if present."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "num_classes" in checkpoint:
        num_classes = checkpoint["num_classes"]
    if isinstance(checkpoint, dict) and "model_name" in checkpoint:
        model_name = checkpoint["model_name"]
    model = get_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    if isinstance(checkpoint, dict) and "classes" in checkpoint:
        model.classes = checkpoint["classes"]
    else:
        model.classes = ["open", "closed"]
    model = model.to(device)
    model.eval()
    return model
