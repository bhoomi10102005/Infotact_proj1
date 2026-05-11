from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import predict_complaint  # noqa: E402


METRICS_DIR = ROOT / "reports" / "metrics"
FIGURES_DIR = ROOT / "reports" / "figures"
DOCS_DIR = ROOT / "docs"

DEPARTMENT_REPORT_PATH = METRICS_DIR / "week2_department_classification_report.csv"
DEPARTMENT_PREDICTIONS_PATH = METRICS_DIR / "week2_department_test_predictions.csv"
DEPARTMENT_CONFUSION_FIGURE_PATH = FIGURES_DIR / "week2_department_confusion_matrix.png"

SENTIMENT_REPORT_PATH = METRICS_DIR / "week3_sentiment_classification_report.csv"
SENTIMENT_PREDICTIONS_PATH = METRICS_DIR / "week3_sentiment_test_predictions.csv"
SENTIMENT_CONFUSION_FIGURE_PATH = FIGURES_DIR / "week3_sentiment_confusion_matrix.png"

FINAL_DEPARTMENT_REPORT_PATH = METRICS_DIR / "final_department_classification_report.csv"
FINAL_DEPARTMENT_CONFUSION_PATH = METRICS_DIR / "final_department_confusion_matrix.csv"
FINAL_SENTIMENT_REPORT_PATH = METRICS_DIR / "final_sentiment_classification_report.csv"
FINAL_SENTIMENT_CONFUSION_PATH = METRICS_DIR / "final_sentiment_confusion_matrix.csv"
FINAL_SAMPLE_PREDICTIONS_PATH = METRICS_DIR / "final_sample_predictions.csv"
FINAL_LIMITATIONS_PATH = METRICS_DIR / "final_model_limitations.md"
FINAL_MANIFEST_PATH = METRICS_DIR / "final_evaluation_manifest.json"

SAMPLE_COMPLAINTS = [
    {
        "sample_id": "sample_001",
        "scenario": "water_supply",
        "text": "There is no water supply in our colony since morning and residents need immediate help.",
    },
    {
        "sample_id": "sample_002",
        "scenario": "sanitation_collection",
        "text": "Garbage has not been collected near the market for 3 days and the smell is becoming unbearable.",
    },
    {
        "sample_id": "sample_003",
        "scenario": "road_damage",
        "text": "The main road has deep potholes near the school and vehicles are slipping during peak hours.",
    },
    {
        "sample_id": "sample_004",
        "scenario": "transport_availability",
        "text": "Bus service is unavailable after 10 PM in our area and commuters are stranded every night.",
    },
    {
        "sample_id": "sample_005",
        "scenario": "electrical_hazard",
        "text": (
            "Power outage and electric wires are sparking near the junction. "
            "Residents report fire risk and need emergency repair."
        ),
    },
]

MODEL_LIMITATIONS = [
    {
        "name": "Duplicate complaint text risk",
        "description": (
            "The dataset contains many repeated complaint texts. Grouped splitting reduces direct train/test leakage, "
            "but repeated templated language can still make validation scores look stronger than real-world performance."
        ),
    },
    {
        "name": "Templated dataset risk",
        "description": (
            "The complaints are highly structured and department-specific. Accuracy on messy, multilingual, incomplete, "
            "or unusually phrased citizen complaints may be lower than the saved metrics."
        ),
    },
    {
        "name": "Noisy priority labels",
        "description": (
            "The same complaint text can appear with different priority values, so priority is not treated as a clean "
            "supervised target in the final package."
        ),
    },
    {
        "name": "Urgency is decision support",
        "description": (
            "The urgency score combines sentiment probabilities with hazard-keyword boosts. It is useful for triage "
            "support, but it is not a verified emergency detector or a replacement for official review."
        ),
    },
]


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required final evaluation input is missing: {path}")


def _copy_classification_report(source_path: Path, output_path: Path) -> pd.DataFrame:
    _require_file(source_path)
    report = pd.read_csv(source_path)
    report.to_csv(output_path, index=False)
    return report


def _save_confusion_matrix(
    predictions_path: Path,
    true_column: str,
    predicted_column: str,
    output_path: Path,
) -> pd.DataFrame:
    _require_file(predictions_path)
    predictions = pd.read_csv(predictions_path)
    labels = sorted(set(predictions[true_column].dropna()).union(set(predictions[predicted_column].dropna())))
    matrix = pd.crosstab(
        predictions[true_column],
        predictions[predicted_column],
        rownames=["actual"],
        colnames=["predicted"],
        dropna=False,
    )
    matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)
    matrix.to_csv(output_path)
    return matrix


def _build_sample_predictions() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sample in SAMPLE_COMPLAINTS:
        prediction = predict_complaint(sample["text"])
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "scenario": sample["scenario"],
                "complaint_text": sample["text"],
                "clean_text": prediction["clean_text"],
                "predicted_department": prediction["predicted_department"],
                "department_confidence": prediction["department_confidence"],
                "predicted_sentiment": prediction["predicted_sentiment"],
                "sentiment_confidence": prediction["sentiment_confidence"],
                "urgency_score": prediction["urgency_score"],
                "urgency_queue": prediction["urgency_queue"],
                "hazard_boost": prediction["hazard_boost"],
                "hazard_terms": "|".join(prediction["hazard_terms"]),
            }
        )
    sample_predictions = pd.DataFrame(rows)
    sample_predictions.to_csv(FINAL_SAMPLE_PREDICTIONS_PATH, index=False)
    return sample_predictions


def _write_limitations() -> None:
    lines = [
        "# Final Model Limitations",
        "",
        "These limitations must be read together with the final metrics before using the models operationally.",
        "",
    ]
    for limitation in MODEL_LIMITATIONS:
        lines.append(f"## {limitation['name']}")
        lines.append("")
        lines.append(limitation["description"])
        lines.append("")

    FINAL_LIMITATIONS_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    _require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def build_final_evaluation_package() -> dict[str, Any]:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    for path in [DEPARTMENT_CONFUSION_FIGURE_PATH, SENTIMENT_CONFUSION_FIGURE_PATH]:
        _require_file(path)

    department_report = _copy_classification_report(DEPARTMENT_REPORT_PATH, FINAL_DEPARTMENT_REPORT_PATH)
    sentiment_report = _copy_classification_report(SENTIMENT_REPORT_PATH, FINAL_SENTIMENT_REPORT_PATH)
    department_confusion = _save_confusion_matrix(
        DEPARTMENT_PREDICTIONS_PATH,
        "department",
        "predicted_department",
        FINAL_DEPARTMENT_CONFUSION_PATH,
    )
    sentiment_confusion = _save_confusion_matrix(
        SENTIMENT_PREDICTIONS_PATH,
        "sentiment_text",
        "predicted_sentiment",
        FINAL_SENTIMENT_CONFUSION_PATH,
    )
    sample_predictions = _build_sample_predictions()
    _write_limitations()

    week2_metrics = _load_json(DOCS_DIR / "week2_metrics.json")
    week3_metrics = _load_json(DOCS_DIR / "week3_metrics.json")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_metrics": {
            "department": {
                "best_model": week2_metrics["best_model_display_name"],
                "test_accuracy": week2_metrics["test_accuracy"],
                "test_f1_macro": week2_metrics["test_f1_macro"],
                "test_f1_weighted": week2_metrics["test_f1_weighted"],
                "misclassified_rows": week2_metrics["misclassified_rows"],
            },
            "sentiment": {
                "best_model": week3_metrics["best_model_display_name"],
                "test_accuracy": week3_metrics["test_accuracy"],
                "test_f1_macro": week3_metrics["test_f1_macro"],
                "test_f1_weighted": week3_metrics["test_f1_weighted"],
                "critical_recall": week3_metrics["critical_recall"],
                "critical_false_negative_rows": week3_metrics["critical_false_negative_rows"],
            },
        },
        "final_artifacts": {
            "department_classification_report": str(FINAL_DEPARTMENT_REPORT_PATH),
            "department_confusion_matrix_csv": str(FINAL_DEPARTMENT_CONFUSION_PATH),
            "department_confusion_matrix_figure": str(DEPARTMENT_CONFUSION_FIGURE_PATH),
            "sentiment_classification_report": str(FINAL_SENTIMENT_REPORT_PATH),
            "sentiment_confusion_matrix_csv": str(FINAL_SENTIMENT_CONFUSION_PATH),
            "sentiment_confusion_matrix_figure": str(SENTIMENT_CONFUSION_FIGURE_PATH),
            "sample_predictions": str(FINAL_SAMPLE_PREDICTIONS_PATH),
            "model_limitations": str(FINAL_LIMITATIONS_PATH),
        },
        "artifact_shapes": {
            "department_report_rows": int(len(department_report)),
            "sentiment_report_rows": int(len(sentiment_report)),
            "department_confusion_shape": list(department_confusion.shape),
            "sentiment_confusion_shape": list(sentiment_confusion.shape),
            "sample_prediction_rows": int(len(sample_predictions)),
        },
        "limitations": MODEL_LIMITATIONS,
    }
    FINAL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_final_evaluation_package()
    print("Final evaluation package generated.")
    print(json.dumps(manifest["final_artifacts"], indent=2))


if __name__ == "__main__":
    main()
