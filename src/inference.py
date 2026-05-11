from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from .data_prep import clean_text
from .urgency import score_urgency


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPARTMENT_MODEL_PATH = PROJECT_ROOT / "models" / "department_pipeline.joblib"
DEFAULT_SENTIMENT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_pipeline.joblib"


def validate_complaint_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Complaint text must be a string.")
    if not text.strip():
        raise ValueError("Complaint text cannot be empty.")
    return text


@lru_cache(maxsize=8)
def _load_artifact(path: str) -> dict[str, Any]:
    return joblib.load(Path(path))


def load_department_artifact(model_path: Path | None = None) -> dict[str, Any]:
    path = model_path or DEFAULT_DEPARTMENT_MODEL_PATH
    return _load_artifact(str(path))


def load_sentiment_artifact(model_path: Path | None = None) -> dict[str, Any]:
    path = model_path or DEFAULT_SENTIMENT_MODEL_PATH
    return _load_artifact(str(path))


def load_model_artifacts(
    department_model_path: Path | None = None,
    sentiment_model_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    return {
        "department": load_department_artifact(department_model_path),
        "sentiment": load_sentiment_artifact(sentiment_model_path),
    }


def _get_class_scores(
    pipeline: Any,
    cleaned_text: str,
    label_key: str,
) -> list[dict[str, Any]]:
    classifier = pipeline.named_steps["clf"]
    if not hasattr(classifier, "predict_proba"):
        return []

    probabilities = pipeline.predict_proba([cleaned_text])[0]
    classes = classifier.classes_
    return sorted(
        [{label_key: str(cls), "confidence": float(prob)} for cls, prob in zip(classes, probabilities)],
        key=lambda item: item["confidence"],
        reverse=True,
    )


def predict_department(text: str, model_path: Path | None = None) -> dict[str, Any]:
    validated_text = validate_complaint_text(text)
    artifact = load_department_artifact(model_path)
    pipeline = artifact["model"]
    cleaned_text = clean_text(validated_text)

    prediction = str(pipeline.predict([cleaned_text])[0])
    scores = _get_class_scores(pipeline, cleaned_text, "department")
    response = {
        "raw_text": validated_text,
        "clean_text": cleaned_text,
        "predicted_department": prediction,
    }

    if scores:
        response["confidence"] = scores[0]["confidence"]
        response["department_scores"] = scores

    return response


def predict_sentiment(text: str, model_path: Path | None = None) -> dict[str, Any]:
    validated_text = validate_complaint_text(text)
    artifact = load_sentiment_artifact(model_path)
    pipeline = artifact["model"]
    cleaned_text = clean_text(validated_text)

    prediction = str(pipeline.predict([cleaned_text])[0])
    scores = _get_class_scores(pipeline, cleaned_text, "sentiment")
    probability_map = {item["sentiment"]: item["confidence"] for item in scores}
    urgency = score_urgency(probability_map, prediction, validated_text)

    response = {
        "raw_text": validated_text,
        "clean_text": cleaned_text,
        "predicted_sentiment": prediction,
        "confidence": scores[0]["confidence"] if scores else None,
        "sentiment_scores": scores,
    }
    response.update(urgency)
    return response


def predict_complaint(
    text: str,
    department_model_path: Path | None = None,
    sentiment_model_path: Path | None = None,
) -> dict[str, Any]:
    validated_text = validate_complaint_text(text)
    cleaned_text = clean_text(validated_text)
    artifacts = load_model_artifacts(department_model_path, sentiment_model_path)

    department_pipeline = artifacts["department"]["model"]
    sentiment_pipeline = artifacts["sentiment"]["model"]

    predicted_department = str(department_pipeline.predict([cleaned_text])[0])
    department_scores = _get_class_scores(department_pipeline, cleaned_text, "department")

    predicted_sentiment = str(sentiment_pipeline.predict([cleaned_text])[0])
    sentiment_scores = _get_class_scores(sentiment_pipeline, cleaned_text, "sentiment")
    sentiment_probability_map = {item["sentiment"]: item["confidence"] for item in sentiment_scores}
    urgency = score_urgency(sentiment_probability_map, predicted_sentiment, validated_text)

    response = {
        "raw_text": validated_text,
        "clean_text": cleaned_text,
        "predicted_department": predicted_department,
        "department_confidence": department_scores[0]["confidence"] if department_scores else None,
        "department_scores": department_scores,
        "predicted_sentiment": predicted_sentiment,
        "sentiment_confidence": sentiment_scores[0]["confidence"] if sentiment_scores else None,
        "sentiment_scores": sentiment_scores,
    }
    response.update(urgency)
    return response
