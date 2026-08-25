"""Bonus integration test for the FastAPI service (beyond the M3 minimum
of one pre-processing + one inference unit test) using FastAPI's
TestClient. Skips gracefully if no trained model artifact is present yet,
so `pytest` still passes in a fresh checkout before training has run.
"""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import MODEL_PATH, app

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="Trained model artifact not present; run src/train.py first"
)


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint(client):
    img = Image.new("RGB", (200, 200), color=(20, 150, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post("/predict", files={"file": ("sample.jpg", buf, "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"cat", "dog"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3
