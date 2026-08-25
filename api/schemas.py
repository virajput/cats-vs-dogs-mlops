"""Pydantic response models for the inference API."""
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class PredictResponse(BaseModel):
    label: str
    probabilities: dict[str, float]
    latency_ms: float


class StatsResponse(BaseModel):
    request_count: int
    prediction_count: int
    avg_latency_ms: float
    predictions_by_class: dict[str, int]
