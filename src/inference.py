"""Model utility / inference functions shared by the FastAPI service and tests.

Separating this from api/main.py means the "model utility/inference
function" required by M3's unit tests can be imported and tested without
spinning up FastAPI, and the exact same code path is used at serving time.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data_preprocessing import CLASSES, resize_and_normalize
from src.model import load_model


def preprocess_image_bytes(image_bytes: bytes) -> torch.Tensor:
    """Raw uploaded bytes -> normalized (1, 3, 224, 224) tensor."""
    image = Image.open(io.BytesIO(image_bytes))
    arr = resize_and_normalize(image)  # (H, W, 3) float32 in [0,1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    return tensor


def predict(model: torch.nn.Module, image_tensor: torch.Tensor) -> dict:
    """Run inference and return a JSON-serializable prediction.

    This is the "model utility/inference function" unit-tested in M3
    (tests/test_inference.py).
    """
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
    probs_list = probs.tolist()
    pred_idx = int(np.argmax(probs_list))
    return {
        "label": CLASSES[pred_idx][:-1],  # "cats" -> "cat", "dogs" -> "dog"
        "probabilities": {CLASSES[i][:-1]: round(float(p), 6) for i, p in enumerate(probs_list)},
    }


def predict_image_bytes(model: torch.nn.Module, image_bytes: bytes) -> dict:
    """Convenience wrapper: raw bytes in, prediction dict out."""
    tensor = preprocess_image_bytes(image_bytes)
    return predict(model, tensor)


_MODEL_CACHE: dict[str, torch.nn.Module] = {}


def get_cached_model(model_path: str | Path) -> torch.nn.Module:
    """Load the model once per process and reuse it (used by the API)."""
    key = str(model_path)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_model(model_path)
    return _MODEL_CACHE[key]
