from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ComplaintRequest(BaseModel):
    text: str = Field(..., description="Raw citizen complaint text.")


class ComplaintBatchRequest(BaseModel):
    complaints: list[ComplaintRequest] = Field(
        ...,
        description="Complaint requests to score in order.",
    )


class DepartmentScore(BaseModel):
    department: str
    confidence: float


class SentimentScore(BaseModel):
    sentiment: str
    confidence: float


class ComplaintPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str
    clean_text: str
    predicted_department: str
    department_confidence: float | None = None
    department_scores: list[DepartmentScore] = Field(default_factory=list)
    predicted_sentiment: str
    sentiment_confidence: float | None = None
    sentiment_scores: list[SentimentScore] = Field(default_factory=list)
    urgency_score: int
    urgency_queue: str
    base_urgency_score: float
    hazard_boost: int
    hazard_terms: list[str] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[ComplaintPrediction]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    model_error: str | None = None
