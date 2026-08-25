"""Baseline CNN model for the Cats-vs-Dogs binary classifier.

A small CNN (not a heavy pretrained backbone) is intentional: the task
requires "at least one baseline model", and the assignment's focus is the
MLOps pipeline around the model, not squeezing out state-of-the-art
accuracy on the (synthetic) dataset.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.data_preprocessing import IMAGE_SIZE


class SimpleCNN(nn.Module):
    """3 conv blocks + 2 FC layers, input 3x224x224 -> 2 class logits."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56 -> 28
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(num_classes: int = 2) -> SimpleCNN:
    return SimpleCNN(num_classes=num_classes)


def save_model(model: nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "image_size": IMAGE_SIZE},
        path,
    )


def load_model(path: str | Path, device: str = "cpu") -> SimpleCNN:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model
