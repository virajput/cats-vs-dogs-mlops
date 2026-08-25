"""FastAPI inference service for the Cats-vs-Dogs classifier (M2, M5).

Endpoints:
  GET  /health   - liveness/readiness check (M2)
  POST /predict  - accepts an image file, returns class label + probabilities (M2)
  GET  /stats    - in-app request-count / latency / prediction counters (M5)
  GET  /metrics  - Prometheus-format metrics (M5)

Logging (M5): every request is logged with method, path, status code, and
latency. For /predict we log the uploaded filename/content-type/size and
the predicted label -- never the raw image bytes -- so nothing sensitive
or large ends up in logs.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from prometheus_fastapi_instrumentator import Instrumentator

from api.schemas import HealthResponse, PredictResponse, StatsResponse
from src.inference import get_cached_model, predict_image_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "baseline_cnn.pt"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("inference_api")

# Simple in-app counters (M5) -- no external dependency required to see
# request count / latency; Prometheus (below) is the richer alternative.
_stats = {
    "request_count": 0,
    "prediction_count": 0,
    "total_latency_ms": 0.0,
    "predictions_by_class": {"cat": 0, "dog": 0},
}

_model = None  # lazily loaded at startup


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model
    try:
        _model = get_cached_model(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    except FileNotFoundError:
        _model = None
        logger.warning("Model file not found at %s; /predict will 503 until it exists", MODEL_PATH)
    yield


app = FastAPI(title="Cats vs Dogs Inference API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    _stats["request_count"] += 1
    _stats["total_latency_ms"] += latency_ms
    logger.info(
        "%s %s -> %s (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
    )
    return response


Instrumentator().instrument(app).expose(app)  # adds GET /metrics


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=_model is not None)


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(file: UploadFile = File(...)) -> PredictResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image_bytes = await file.read()
    # Log metadata only -- never the image bytes themselves.
    logger.info(
        "predict request: filename=%s content_type=%s size_bytes=%d",
        file.filename,
        file.content_type,
        len(image_bytes),
    )

    start = time.perf_counter()
    try:
        result = predict_image_bytes(_model, image_bytes)
    except Exception as exc:  # noqa: BLE001 - surface as a client error
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc
    latency_ms = (time.perf_counter() - start) * 1000

    _stats["prediction_count"] += 1
    _stats["predictions_by_class"][result["label"]] += 1
    logger.info("prediction: label=%s latency_ms=%.2f", result["label"], latency_ms)

    return PredictResponse(
        label=result["label"], probabilities=result["probabilities"], latency_ms=latency_ms
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    avg_latency = (
        _stats["total_latency_ms"] / _stats["request_count"] if _stats["request_count"] else 0.0
    )
    return StatsResponse(
        request_count=_stats["request_count"],
        prediction_count=_stats["prediction_count"],
        avg_latency_ms=round(avg_latency, 3),
        predictions_by_class=_stats["predictions_by_class"],
    )
