from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(pretrained: bool = False) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def save_checkpoint(
    path: str,
    model: nn.Module,
    image_size: int,
    threshold: float,
    class_names: tuple[str, str],
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "image_size": image_size,
            "threshold": threshold,
            "class_names": class_names,
        },
        path,
    )


def load_checkpoint(path: str, map_location: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location=map_location)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint

