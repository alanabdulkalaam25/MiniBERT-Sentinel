"""FastAPI service for MiniBERT Sentinel.

The model is loaded once during the lifespan startup, never per request.
Raw message text is never logged or persisted by this service.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    Prediction,
)
from src import config
from src.predictor import SentinelPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = SentinelPredictor()
    yield
    app.state.predictor = None


app = FastAPI(
    title="MiniBERT Sentinel",
    version=config.MODEL_VERSION,
    description=(
        "Fine-tuned DistilBERT classifier that flags spam/smishing-style SMS. "
        "Not a phishing verdict; use alongside other signals."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _get_predictor(request: Request) -> SentinelPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return predictor


def _validate_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(status_code=400, detail="text must be a non-empty string")
    if len(text) > config.MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"text exceeds the {config.MAX_INPUT_CHARS}-character limit",
        )
    return text


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        model_version=config.MODEL_VERSION,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    return ModelInfoResponse(**_get_predictor(request).model_info())


@app.post("/predict", response_model=Prediction)
def predict(payload: PredictRequest, request: Request) -> Prediction:
    predictor = _get_predictor(request)
    text = _validate_text(payload.text)
    return Prediction(**predictor.predict(text))


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(payload: BatchPredictRequest, request: Request) -> list[Prediction]:
    predictor = _get_predictor(request)
    if not payload.texts:
        raise HTTPException(status_code=400, detail="texts must not be empty")
    if len(payload.texts) > config.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"at most {config.MAX_BATCH_SIZE} texts per request",
        )
    texts = [_validate_text(t) for t in payload.texts]
    return [Prediction(**p) for p in predictor.predict_batch(texts)]
