from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .data_prep import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPARTMENT_MODEL_PATH = PROJECT_ROOT / "models" / "department_pipeline.joblib"


def load_department_artifact(model_path: Path | None = None) -> dict[str, Any]:
    path = model_path or DEFAULT_DEPARTMENT_MODEL_PATH
    return joblib.load(path)


def predict_department(text: str, model_path: Path | None = None) -> dict[str, Any]:
    artifact = load_department_artifact(model_path)
    pipeline = artifact["model"]
    cleaned_text = clean_text(text)

    prediction = pipeline.predict([cleaned_text])[0]
    response = {
        "raw_text": text,
        "clean_text": cleaned_text,
        "predicted_department": prediction,
    }

    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        probabilities = pipeline.predict_proba([cleaned_text])[0]
        classes = pipeline.named_steps["clf"].classes_
        scores = sorted(
            [{"department": cls, "confidence": float(prob)} for cls, prob in zip(classes, probabilities)],
            key=lambda item: item["confidence"],
            reverse=True,
        )
        response["confidence"] = scores[0]["confidence"]
        response["department_scores"] = scores

    return response
