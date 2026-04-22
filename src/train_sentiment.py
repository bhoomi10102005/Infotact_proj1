from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import pandas as pd
import seaborn as sns
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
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

from .data_prep import (
    PROCESSED_DATA_PATH,
    SENTIMENT_DISPLAY_ORDER,
    SENTIMENT_LABEL_MAP,
    load_sentiment_training_frame,
)
from .urgency import score_urgency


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
            name="logreg_word_balanced",
            display_name="TF-IDF Word (1-2 grams) + Logistic Regression",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**word_vectorizer)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            C=4.0,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            preference_rank=1,
        ),
        ModelSpec(
            name="svm_word_calibrated",
            display_name="TF-IDF Word (1-2 grams) + Calibrated Linear SVM",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**word_vectorizer)),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(C=1.0, class_weight="balanced"),
                            cv=3,
                        ),
                    ),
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
                    ("clf", MultinomialNB(alpha=0.2)),
                ]
            ),
            preference_rank=3,
        ),
        ModelSpec(
            name="logreg_char_balanced",
            display_name="TF-IDF Char (3-5 grams) + Logistic Regression",
            pipeline=Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**char_vectorizer)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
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
    train_idx, test_idx = next(splitter.split(df["clean_text"], df["sentiment_text"], groups=df["text"]))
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
            train_df["sentiment_text"],
            cv=cv,
            groups=train_df["text"],
            scoring=["accuracy", "f1_macro", "f1_weighted", "recall_macro"],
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
                "cv_recall_macro_mean": round(float(scores["test_recall_macro"].mean()), 6),
                "cv_recall_macro_std": round(float(scores["test_recall_macro"].std()), 6),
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
    sns.barplot(data=plot_df, x="cv_f1_macro_mean", y="display_name", ax=ax, color="#2D6A4F")
    ax.set_title("Week 3 Sentiment Baseline Comparison by Macro F1")
    ax.set_xlabel("Cross-Validated Macro F1")
    ax.set_ylabel("Model")
    ax.set_xlim(0, 1.02)

    for index, value in enumerate(plot_df["cv_f1_macro_mean"]):
        ax.text(value + 0.005, index, f"{value:.3f}", va="center")

    fig.tight_layout()
    output_path = FIGURES_DIR / "week3_sentiment_baseline_comparison.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _extract_feature_source(pipeline: Pipeline) -> tuple[list[str], Any] | None:
    classifier = pipeline.named_steps["clf"]
    if hasattr(classifier, "coef_"):
        return list(classifier.classes_), classifier.coef_
    if hasattr(classifier, "feature_log_prob_"):
        return list(classifier.classes_), classifier.feature_log_prob_
    if hasattr(classifier, "calibrated_classifiers_") and classifier.calibrated_classifiers_:
        estimator = classifier.calibrated_classifiers_[0].estimator
        if hasattr(estimator, "coef_"):
            return list(estimator.classes_), estimator.coef_
    return None


def extract_top_features(fitted_pipeline: Pipeline, top_n: int = 12) -> pd.DataFrame:
    vectorizer: TfidfVectorizer = fitted_pipeline.named_steps["tfidf"]
    feature_source = _extract_feature_source(fitted_pipeline)

    if feature_source is None:
        return pd.DataFrame(columns=["sentiment", "feature", "weight"])

    classes, weight_matrix = feature_source
    feature_names = vectorizer.get_feature_names_out()
    rows: list[dict[str, Any]] = []
    for index, sentiment in enumerate(classes):
        weights = weight_matrix[index]
        top_idx = weights.argsort()[-top_n:][::-1]
        for feature_index in top_idx:
            rows.append(
                {
                    "sentiment": sentiment,
                    "feature": feature_names[feature_index],
                    "weight": round(float(weights[feature_index]), 6),
                }
            )
    return pd.DataFrame(rows)


def plot_top_features(top_features: pd.DataFrame) -> Path | None:
    if top_features.empty:
        return None

    sentiments = [label for label in SENTIMENT_DISPLAY_ORDER if label in set(top_features["sentiment"])]
    fig, axes = plt.subplots(len(sentiments), 1, figsize=(14, 4 * len(sentiments)))
    if len(sentiments) == 1:
        axes = [axes]

    for ax, sentiment in zip(axes, sentiments):
        subset = top_features[top_features["sentiment"] == sentiment].sort_values("weight", ascending=True)
        sns.barplot(data=subset, x="weight", y="feature", ax=ax, color="#40916C")
        ax.set_title(f"Top Weighted Features for {sentiment}")
        ax.set_xlabel("Coefficient Weight")
        ax.set_ylabel("")

    fig.tight_layout()
    output_path = FIGURES_DIR / "week3_sentiment_top_features.png"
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
        cmap="Greens",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Sentiment Classification Confusion Matrix")
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")
    fig.tight_layout()
    output_path = FIGURES_DIR / "week3_sentiment_confusion_matrix.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_urgency_distribution(urgency_summary: pd.DataFrame) -> Path:
    plot_df = urgency_summary.copy()
    plot_df["queue"] = pd.Categorical(plot_df["queue"], categories=["low", "medium", "high", "immediate"], ordered=True)
    plot_df = plot_df.sort_values("queue")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_df, x="queue", y="rows", ax=ax, color="#1B4332")
    ax.set_title("Week 3 Urgency Queue Distribution")
    ax.set_xlabel("Urgency Queue")
    ax.set_ylabel("Rows")

    for index, row in plot_df.reset_index(drop=True).iterrows():
        ax.text(index, row["rows"] + 1, f"{int(row['rows'])}", ha="center")

    fig.tight_layout()
    output_path = FIGURES_DIR / "week3_urgency_queue_distribution.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_artifact(fitted_pipeline: Pipeline, metadata: dict[str, Any]) -> Path:
    output_path = MODELS_DIR / "sentiment_pipeline.joblib"
    artifact = {
        "model": fitted_pipeline,
        "metadata": metadata,
    }
    joblib.dump(artifact, output_path)
    return output_path


def run_training_pipeline(processed_path: Path | None = None) -> dict[str, Any]:
    ensure_output_dirs()
    dataset = load_sentiment_training_frame(processed_path or PROCESSED_DATA_PATH, deduplicate=True)
    raw_dataset = pd.read_csv(processed_path or PROCESSED_DATA_PATH)

    train_df, test_df = split_train_test(dataset)
    model_specs = build_model_specs()
    baseline_results = evaluate_baselines(train_df, model_specs)
    best_spec = choose_best_model(baseline_results, model_specs)

    fitted_pipeline = best_spec.pipeline.fit(train_df["clean_text"], train_df["sentiment_text"])
    y_pred = fitted_pipeline.predict(test_df["clean_text"])
    labels = [label for label in SENTIMENT_DISPLAY_ORDER if label in set(dataset["sentiment_text"])]

    classification = classification_report(
        test_df["sentiment_text"],
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    classification_df = pd.DataFrame(classification).transpose().reset_index().rename(columns={"index": "label"})
    predictions_df = test_df.copy()
    predictions_df["predicted_sentiment"] = y_pred
    predictions_df["is_correct"] = predictions_df["sentiment_text"] == predictions_df["predicted_sentiment"]

    classifier = fitted_pipeline.named_steps["clf"]
    probabilities = fitted_pipeline.predict_proba(test_df["clean_text"])
    probability_columns = [f"prob_{label.lower()}" for label in classifier.classes_]
    probability_df = pd.DataFrame(probabilities, columns=probability_columns, index=predictions_df.index)
    predictions_df = pd.concat([predictions_df, probability_df], axis=1)
    predictions_df["predicted_confidence"] = probabilities.max(axis=1)

    urgency_rows = []
    for row_index, row in predictions_df.iterrows():
        probability_map = {
            label: float(probabilities[row_index, class_index])
            for class_index, label in enumerate(classifier.classes_)
        }
        urgency_rows.append(score_urgency(probability_map, row["predicted_sentiment"], row["text"]))
    urgency_df = pd.DataFrame(urgency_rows)
    predictions_df = pd.concat([predictions_df, urgency_df], axis=1)
    predictions_df["hazard_terms"] = predictions_df["hazard_terms"].apply(lambda terms: "|".join(terms))

    top_features = extract_top_features(fitted_pipeline, top_n=12)
    critical_false_negatives = predictions_df[
        (predictions_df["sentiment_text"] == "Critical")
        & (predictions_df["predicted_sentiment"] != "Critical")
    ].copy()
    urgency_summary = (
        predictions_df.groupby("urgency_queue", dropna=False)
        .agg(
            rows=("urgency_queue", "size"),
            average_score=("urgency_score", "mean"),
            max_score=("urgency_score", "max"),
        )
        .reset_index()
        .rename(columns={"urgency_queue": "queue"})
    )
    urgency_summary["average_score"] = urgency_summary["average_score"].round(4)

    baseline_csv_path = METRICS_DIR / "week3_sentiment_baseline_results.csv"
    classification_csv_path = METRICS_DIR / "week3_sentiment_classification_report.csv"
    predictions_csv_path = METRICS_DIR / "week3_sentiment_test_predictions.csv"
    top_features_csv_path = METRICS_DIR / "week3_sentiment_top_features.csv"
    critical_false_negatives_path = METRICS_DIR / "week3_critical_false_negatives.csv"
    urgency_summary_path = METRICS_DIR / "week3_urgency_queue_summary.csv"

    baseline_results.to_csv(baseline_csv_path, index=False)
    classification_df.to_csv(classification_csv_path, index=False)
    predictions_df.to_csv(predictions_csv_path, index=False)
    top_features.to_csv(top_features_csv_path, index=False)
    critical_false_negatives.to_csv(critical_false_negatives_path, index=False)
    urgency_summary.to_csv(urgency_summary_path, index=False)

    baseline_fig_path = plot_baseline_results(baseline_results)
    confusion_fig_path = plot_confusion_matrix(test_df["sentiment_text"], predictions_df["predicted_sentiment"], labels)
    top_features_fig_path = plot_top_features(top_features)
    urgency_fig_path = plot_urgency_distribution(urgency_summary)

    critical_row = classification_df[classification_df["label"] == "Critical"]
    critical_precision = float(critical_row["precision"].iloc[0])
    critical_recall = float(critical_row["recall"].iloc[0])
    critical_f1 = float(critical_row["f1-score"].iloc[0])
    transformer_needed = critical_recall < 0.95 or float(f1_score(test_df["sentiment_text"], y_pred, average="macro")) < 0.95

    model_metadata = {
        "best_model_name": best_spec.name,
        "best_model_display_name": best_spec.display_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_feature": "clean_text",
        "target": "sentiment_text",
        "target_label_mapping": SENTIMENT_LABEL_MAP,
        "deduplicated_on": ["text", "sentiment_text"],
        "grouped_split_column": "text",
        "dataset_rows_raw": int(len(raw_dataset)),
        "dataset_rows_deduplicated": int(len(dataset)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "sentiment_labels": labels,
        "urgency_queue_thresholds": {
            "low": [0, 24],
            "medium": [25, 49],
            "high": [50, 74],
            "immediate": [75, 100],
        },
        "urgency_rule_note": "Urgency combines sentiment probabilities with capped boosts for explicit hazard language.",
    }

    model_path = save_artifact(fitted_pipeline, model_metadata)
    metadata_path = MODELS_DIR / "sentiment_metadata.json"
    metadata_path.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    high_or_immediate_rate = float(
        (
            predictions_df["urgency_queue"].isin(["high", "immediate"])
            & (predictions_df["sentiment_text"] == "Critical")
        ).sum()
    ) / max(1, int((predictions_df["sentiment_text"] == "Critical").sum()))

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
        "cv_recall_macro_mean": float(baseline_results.iloc[0]["cv_recall_macro_mean"]),
        "test_accuracy": float(accuracy_score(test_df["sentiment_text"], y_pred)),
        "test_f1_macro": float(f1_score(test_df["sentiment_text"], y_pred, average="macro")),
        "test_f1_weighted": float(f1_score(test_df["sentiment_text"], y_pred, average="weighted")),
        "critical_precision": critical_precision,
        "critical_recall": critical_recall,
        "critical_f1": critical_f1,
        "critical_test_rows": int((predictions_df["sentiment_text"] == "Critical").sum()),
        "critical_false_negative_rows": int(len(critical_false_negatives)),
        "critical_high_or_immediate_rate": high_or_immediate_rate,
        "misclassified_rows": int((predictions_df["is_correct"] == False).sum()),  # noqa: E712
        "mean_urgency_score": float(predictions_df["urgency_score"].mean()),
        "max_urgency_score": int(predictions_df["urgency_score"].max()),
        "transformer_experiment_required": transformer_needed,
        "transformer_recommendation": (
            "Critical recall is already strong enough that a transformer experiment is not required for the Week 3 milestone."
            if not transformer_needed
            else "Critical recall is below the preferred threshold, so a transformer experiment should be the next escalation."
        ),
        "baseline_results_path": str(baseline_csv_path),
        "classification_report_path": str(classification_csv_path),
        "predictions_path": str(predictions_csv_path),
        "top_features_path": str(top_features_csv_path),
        "critical_false_negatives_path": str(critical_false_negatives_path),
        "urgency_summary_path": str(urgency_summary_path),
        "baseline_figure_path": str(baseline_fig_path),
        "confusion_figure_path": str(confusion_fig_path),
        "top_features_figure_path": str(top_features_fig_path) if top_features_fig_path else None,
        "urgency_figure_path": str(urgency_fig_path),
        "model_path": str(model_path),
        "model_metadata_path": str(metadata_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_note": "Priority was excluded from supervision because identical complaints can carry different priority values; urgency is produced from sentiment probabilities plus hazard rules instead.",
    }

    summary_path = DOCS_DIR / "week3_metrics.json"
    summary_path.write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")

    return {
        "baseline_results": baseline_results,
        "classification_report": classification_df,
        "predictions": predictions_df,
        "top_features": top_features,
        "critical_false_negatives": critical_false_negatives,
        "urgency_summary": urgency_summary,
        "summary_metrics": summary_metrics,
    }


def main() -> None:
    results = run_training_pipeline()
    metrics = results["summary_metrics"]
    print("Week 3 sentiment training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
