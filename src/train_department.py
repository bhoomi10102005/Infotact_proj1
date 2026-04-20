from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import joblib
import pandas as pd
import seaborn as sns
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_prep import PROCESSED_DATA_PATH, load_department_training_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    pipeline: Pipeline
    preference_rank: int


def ensure_output_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def build_model_specs() -> list[ModelSpec]:
    word_vectorizer = dict(ngram_range=(1, 2), min_df=2, max_df=0.98, sublinear_tf=True)
    char_vectorizer = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)

    return [
        ModelSpec(
            name="logreg_word",
            display_name="TF-IDF Word (1-2 grams) + Logistic Regression",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**word_vectorizer)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1500,
                            C=4.0,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            preference_rank=1,
        ),
        ModelSpec(
            name="svm_word",
            display_name="TF-IDF Word (1-2 grams) + Linear SVM",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**word_vectorizer)),
                    ("clf", LinearSVC(C=1.0, class_weight="balanced")),
                ]
            ),
            preference_rank=2,
        ),
        ModelSpec(
            name="nb_word",
            display_name="TF-IDF Word (1-2 grams) + Multinomial Naive Bayes",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**word_vectorizer)),
                    ("clf", MultinomialNB(alpha=0.3)),
                ]
            ),
            preference_rank=3,
        ),
        ModelSpec(
            name="logreg_char",
            display_name="TF-IDF Char (3-5 grams) + Logistic Regression",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**char_vectorizer)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1500,
                            C=3.0,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            preference_rank=4,
        ),
    ]


def split_train_test(
    df: pd.DataFrame,
    random_state: int = 42,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df["clean_text"], df["department"], groups=df["text"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def evaluate_baselines(train_df: pd.DataFrame, model_specs: list[ModelSpec]) -> pd.DataFrame:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rows: list[dict[str, Any]] = []

    for spec in model_specs:
        scores = cross_validate(
            spec.pipeline,
            train_df["clean_text"],
            train_df["department"],
            cv=cv,
            groups=train_df["text"],
            scoring=["accuracy", "f1_macro", "f1_weighted"],
            n_jobs=1,
            return_train_score=False,
        )

        rows.append(
            {
                "model_name": spec.name,
                "display_name": spec.display_name,
                "preference_rank": spec.preference_rank,
                "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 6),
                "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 6),
                "cv_f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 6),
                "cv_f1_macro_std": round(float(scores["test_f1_macro"].std()), 6),
                "cv_f1_weighted_mean": round(float(scores["test_f1_weighted"].mean()), 6),
                "cv_f1_weighted_std": round(float(scores["test_f1_weighted"].std()), 6),
            }
        )

    results = pd.DataFrame(rows).sort_values(
        by=["cv_f1_macro_mean", "cv_accuracy_mean", "preference_rank"],
        ascending=[False, False, True],
    )
    return results.reset_index(drop=True)


def choose_best_model(baseline_results: pd.DataFrame, model_specs: list[ModelSpec]) -> ModelSpec:
    best_name = baseline_results.iloc[0]["model_name"]
    spec_map = {spec.name: spec for spec in model_specs}
    return spec_map[best_name]


def plot_baseline_results(baseline_results: pd.DataFrame) -> Path:
    plot_df = baseline_results.sort_values("cv_f1_macro_mean", ascending=True)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=plot_df, x="cv_f1_macro_mean", y="display_name", ax=ax, color="#4C72B0")
    ax.set_title("Week 2 Baseline Comparison by Macro F1")
    ax.set_xlabel("Cross-Validated Macro F1")
    ax.set_ylabel("Model")
    ax.set_xlim(0, 1.02)

    for index, value in enumerate(plot_df["cv_f1_macro_mean"]):
        ax.text(value + 0.005, index, f"{value:.3f}", va="center")

    fig.tight_layout()
    output_path = FIGURES_DIR / "week2_department_baseline_comparison.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def extract_top_features(fitted_pipeline: Pipeline, top_n: int = 12) -> pd.DataFrame:
    vectorizer: TfidfVectorizer = fitted_pipeline.named_steps["tfidf"]
    classifier = fitted_pipeline.named_steps["clf"]

    if not hasattr(classifier, "coef_"):
        return pd.DataFrame(columns=["department", "feature", "weight"])

    feature_names = vectorizer.get_feature_names_out()
    rows: list[dict[str, Any]] = []
    for index, department in enumerate(classifier.classes_):
        weights = classifier.coef_[index]
        top_idx = weights.argsort()[-top_n:][::-1]
        for feature_index in top_idx:
            rows.append(
                {
                    "department": department,
                    "feature": feature_names[feature_index],
                    "weight": round(float(weights[feature_index]), 6),
                }
            )
    return pd.DataFrame(rows)


def plot_top_features(top_features: pd.DataFrame) -> Path | None:
    if top_features.empty:
        return None

    departments = top_features["department"].unique().tolist()
    fig, axes = plt.subplots(len(departments), 1, figsize=(14, 4 * len(departments)))
    if len(departments) == 1:
        axes = [axes]

    for ax, department in zip(axes, departments):
        subset = top_features[top_features["department"] == department].sort_values("weight", ascending=True)
        sns.barplot(data=subset, x="weight", y="feature", ax=ax, color="#55A868")
        ax.set_title(f"Top Weighted Features for {department}")
        ax.set_xlabel("Coefficient Weight")
        ax.set_ylabel("")

    fig.tight_layout()
    output_path = FIGURES_DIR / "week2_department_top_features.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> Path:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Department Classification Confusion Matrix")
    ax.set_xlabel("Predicted Department")
    ax.set_ylabel("Actual Department")
    fig.tight_layout()
    output_path = FIGURES_DIR / "week2_department_confusion_matrix.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_artifact(fitted_pipeline: Pipeline, metadata: dict[str, Any]) -> Path:
    output_path = MODELS_DIR / "department_pipeline.joblib"
    artifact = {
        "model": fitted_pipeline,
        "metadata": metadata,
    }
    joblib.dump(artifact, output_path)
    return output_path


def run_training_pipeline(processed_path: Path | None = None) -> dict[str, Any]:
    ensure_output_dirs()
    dataset = load_department_training_frame(processed_path or PROCESSED_DATA_PATH, deduplicate=True)
    raw_dataset = pd.read_csv(processed_path or PROCESSED_DATA_PATH)

    train_df, test_df = split_train_test(dataset)
    model_specs = build_model_specs()
    baseline_results = evaluate_baselines(train_df, model_specs)
    best_spec = choose_best_model(baseline_results, model_specs)

    fitted_pipeline = best_spec.pipeline.fit(train_df["clean_text"], train_df["department"])
    y_pred = fitted_pipeline.predict(test_df["clean_text"])
    labels = sorted(dataset["department"].unique().tolist())

    classification = classification_report(
        test_df["department"],
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    classification_df = pd.DataFrame(classification).transpose().reset_index().rename(columns={"index": "label"})
    predictions_df = test_df.copy()
    predictions_df["predicted_department"] = y_pred
    predictions_df["is_correct"] = predictions_df["department"] == predictions_df["predicted_department"]

    if hasattr(fitted_pipeline.named_steps["clf"], "predict_proba"):
        proba = fitted_pipeline.predict_proba(test_df["clean_text"])
        predictions_df["predicted_confidence"] = proba.max(axis=1)
    else:
        predictions_df["predicted_confidence"] = None

    top_features = extract_top_features(fitted_pipeline, top_n=12)

    baseline_csv_path = METRICS_DIR / "week2_department_baseline_results.csv"
    classification_csv_path = METRICS_DIR / "week2_department_classification_report.csv"
    predictions_csv_path = METRICS_DIR / "week2_department_test_predictions.csv"
    top_features_csv_path = METRICS_DIR / "week2_department_top_features.csv"

    baseline_results.to_csv(baseline_csv_path, index=False)
    classification_df.to_csv(classification_csv_path, index=False)
    predictions_df.to_csv(predictions_csv_path, index=False)
    top_features.to_csv(top_features_csv_path, index=False)

    baseline_fig_path = plot_baseline_results(baseline_results)
    confusion_fig_path = plot_confusion_matrix(test_df["department"], predictions_df["predicted_department"], labels)
    top_features_fig_path = plot_top_features(top_features)

    model_metadata = {
        "best_model_name": best_spec.name,
        "best_model_display_name": best_spec.display_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_feature": "clean_text",
        "target": "department",
        "deduplicated_on": ["text", "department"],
        "grouped_split_column": "text",
        "dataset_rows_raw": int(len(raw_dataset)),
        "dataset_rows_deduplicated": int(len(dataset)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "department_labels": labels,
    }

    model_path = save_artifact(fitted_pipeline, model_metadata)
    metadata_path = MODELS_DIR / "department_metadata.json"
    metadata_path.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    summary_metrics = {
        "dataset_rows_raw": int(len(raw_dataset)),
        "dataset_rows_deduplicated": int(len(dataset)),
        "duplicate_rows_removed": int(len(raw_dataset) - len(dataset)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "best_model_name": best_spec.name,
        "best_model_display_name": best_spec.display_name,
        "cv_accuracy_mean": float(baseline_results.iloc[0]["cv_accuracy_mean"]),
        "cv_f1_macro_mean": float(baseline_results.iloc[0]["cv_f1_macro_mean"]),
        "cv_f1_weighted_mean": float(baseline_results.iloc[0]["cv_f1_weighted_mean"]),
        "test_accuracy": float(accuracy_score(test_df["department"], y_pred)),
        "test_f1_macro": float(f1_score(test_df["department"], y_pred, average="macro")),
        "test_f1_weighted": float(f1_score(test_df["department"], y_pred, average="weighted")),
        "misclassified_rows": int((predictions_df["is_correct"] == False).sum()),  # noqa: E712
        "baseline_results_path": str(baseline_csv_path),
        "classification_report_path": str(classification_csv_path),
        "predictions_path": str(predictions_csv_path),
        "top_features_path": str(top_features_csv_path),
        "baseline_figure_path": str(baseline_fig_path),
        "confusion_figure_path": str(confusion_fig_path),
        "top_features_figure_path": str(top_features_fig_path) if top_features_fig_path else None,
        "model_path": str(model_path),
        "model_metadata_path": str(metadata_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_note": "Metrics are perfect on grouped splits because the dataset is highly templated and department-specific; real-world generalization may be lower.",
    }

    summary_path = DOCS_DIR / "week2_metrics.json"
    summary_path.write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")

    return {
        "baseline_results": baseline_results,
        "classification_report": classification_df,
        "predictions": predictions_df,
        "top_features": top_features,
        "summary_metrics": summary_metrics,
    }


def main() -> None:
    results = run_training_pipeline()
    metrics = results["summary_metrics"]
    print("Week 2 department training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
