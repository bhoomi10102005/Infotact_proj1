from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.inference import load_model_artifacts, predict_complaint

from .schemas import (
    BatchPredictionResponse,
    ComplaintBatchRequest,
    ComplaintPrediction,
    ComplaintRequest,
    HealthResponse,
)


def _format_exception(exc: Exception) -> str:
    return f"{exc.__class__.__name__}: {exc}"


def warm_model_cache(app: FastAPI) -> None:
    try:
        load_model_artifacts()
        app.state.model_error = None
    except Exception as exc:  # noqa: BLE001
        app.state.model_error = _format_exception(exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    warm_model_cache(app)
    yield


app = FastAPI(
    title="Citizen Grievance Prediction API",
    description="Predicts department, sentiment, and urgency for citizen complaint text.",
    version="1.0.0",
    lifespan=lifespan,
)


def _predict_or_raise(text: str) -> dict:
    try:
        prediction = predict_complaint(text)
        app.state.model_error = None
        return prediction
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        app.state.model_error = _format_exception(exc)
        raise HTTPException(
            status_code=500,
            detail=f"Model artifacts are missing or unreadable: {_format_exception(exc)}",
        ) from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_error = getattr(app.state, "model_error", None)
    return HealthResponse(
        status="ok" if model_error is None else "degraded",
        models_loaded=model_error is None,
        model_error=model_error,
    )


@app.post("/predict", response_model=ComplaintPrediction)
def predict(request: ComplaintRequest) -> dict:
    return _predict_or_raise(request.text)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: ComplaintBatchRequest) -> BatchPredictionResponse:
    if not request.complaints:
        raise HTTPException(status_code=400, detail="Batch request must include at least one complaint.")

    predictions = []
    for index, complaint in enumerate(request.complaints):
        try:
            predictions.append(_predict_or_raise(complaint.text))
        except HTTPException as exc:
            if exc.status_code == 400:
                raise HTTPException(
                    status_code=400,
                    detail=f"Complaint at index {index}: {exc.detail}",
                ) from exc
            raise

    return BatchPredictionResponse(count=len(predictions), predictions=predictions)
