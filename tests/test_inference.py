"""Unit tests for the model inference/utility function (M3 requirement).

Uses a freshly (randomly) initialized model rather than the trained
checkpoint so these tests have no dependency on models/baseline_cnn.pt
existing or on training having been run -- they verify the *contract* of
predict(): correct output shape/keys/value ranges, independent of accuracy.
"""
import io

import torch
from PIL import Image

from src.inference import predict, predict_image_bytes, preprocess_image_bytes
from src.model import build_model


def _sample_image_bytes(size=(180, 220), color=(10, 200, 50)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_preprocess_image_bytes_shape():
    tensor = preprocess_image_bytes(_sample_image_bytes())
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_predict_returns_valid_label_and_probabilities():
    model = build_model()
    tensor = preprocess_image_bytes(_sample_image_bytes())
    result = predict(model, tensor)

    assert result["label"] in {"cat", "dog"}
    assert set(result["probabilities"].keys()) == {"cat", "dog"}
    total_prob = sum(result["probabilities"].values())
    assert abs(total_prob - 1.0) < 1e-4
    for p in result["probabilities"].values():
        assert 0.0 <= p <= 1.0


def test_predict_image_bytes_end_to_end():
    model = build_model()
    result = predict_image_bytes(model, _sample_image_bytes())
    assert "label" in result and "probabilities" in result
