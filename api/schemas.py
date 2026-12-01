"""Pydantic schemas for the MiniBERT Sentinel API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., description="SMS-style message to classify")


class Probabilities(BaseModel):
    ham: float
    spam: float


class Prediction(BaseModel):
    label: str
    is_spam: bool
    confidence: float
    probabilities: Probabilities
    model_version: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., description="1-64 messages")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_version: str
    base_model: str
    fine_tuned: bool
    threshold: float
    max_length: int
    model_source: str
    labels: list[str]
    test_metrics: dict | None = None
    data: dict | None = None
