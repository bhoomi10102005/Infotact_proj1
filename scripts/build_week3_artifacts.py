from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train_sentiment import DOCS_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR  # noqa: E402
from src.train_sentiment import run_training_pipeline  # noqa: E402


NOTEBOOK_PATH = ROOT / "week3_sentiment_modeling.ipynb"
SUMMARY_PATH = DOCS_DIR / "week3_summary.md"
METRICS_PATH = DOCS_DIR / "week3_metrics.json"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                # Week 3 - Sentiment Analysis and Urgency Scoring

                This notebook implements the Week 3 milestone for the grievance analysis system. The goal is to classify complaint sentiment safely and convert model output into an explainable urgency queue for officials.

                **Week 3 goals**
                - reuse the Week 1 cleaned complaint text
                - create a grouped train/test split that keeps duplicate texts together
                - compare classical sentiment baselines with an explicit focus on `Critical` recall
                - save the best sentiment model
                - map sentiment probabilities into a `0-100` urgency score with hazard boosts
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                from pathlib import Path
                import json

                import pandas as pd
                from IPython.display import Image, Markdown, display

                from src.inference import predict_sentiment

                ROOT = Path.cwd()
                FIGURES_DIR = ROOT / "reports" / "figures"
                METRICS_DIR = ROOT / "reports" / "metrics"
                DOCS_DIR = ROOT / "docs"
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Training Run

                The Week 3 builder runs the full sentiment pipeline before executing this notebook. That pipeline:
                - loads the Week 1 processed dataset
                - removes exact duplicate `text + sentiment_text` rows for training efficiency
                - evaluates multiple grouped baselines
                - fits the best probabilistic sentiment model
                - saves metrics, figures, the serialized model, and urgency-scoring outputs
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                summary_metrics = json.loads((DOCS_DIR / "week3_metrics.json").read_text(encoding="utf-8"))
                display(Markdown("### Training Summary Metrics"))
                display(pd.Series(summary_metrics))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Dataset Preparation

                Week 3 follows the same leakage-safe policy as Week 2. The dataset contains many exact duplicate complaint texts, so grouped splitting by original `text` remains mandatory.

                In this implementation:
                - the model trains on `clean_text`
                - exact duplicate `text + sentiment_text` rows are removed before training
                - grouped splitting uses the original `text` field as the grouping key
                - `priority` is intentionally excluded from supervision because it is noisy for repeated complaints
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                dataset_markdown = (
                    f"**Raw rows:** {summary_metrics['dataset_rows_raw']:,}  \\n"
                    f"**Deduplicated rows used for modeling:** {summary_metrics['dataset_rows_deduplicated']:,}  \\n"
                    f"**Duplicate rows removed:** {summary_metrics['duplicate_rows_removed']:,}  \\n"
                    f"**Training rows:** {summary_metrics['train_rows']:,}  \\n"
                    f"**Test rows:** {summary_metrics['test_rows']:,}"
                )
                display(Markdown(dataset_markdown))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Baseline Comparison

                The classical baselines below are compared with grouped cross-validation:
                - TF-IDF word n-grams + Logistic Regression
                - TF-IDF word n-grams + Calibrated Linear SVM
                - TF-IDF word n-grams + Multinomial Naive Bayes
                - TF-IDF character n-grams + Logistic Regression
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                baseline_results = pd.read_csv(METRICS_DIR / "week3_sentiment_baseline_results.csv")
                display(baseline_results)
                display(Image(filename=str(FIGURES_DIR / "week3_sentiment_baseline_comparison.png")))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Test Set Evaluation

                After selecting the best baseline by grouped cross-validated macro F1, the chosen model is retrained on the training split and evaluated on the held-out test split with special attention to `Critical` recall.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                classification_report_df = pd.read_csv(METRICS_DIR / "week3_sentiment_classification_report.csv")
                predictions_df = pd.read_csv(METRICS_DIR / "week3_sentiment_test_predictions.csv")

                model_markdown = (
                    f"**Best model:** {summary_metrics['best_model_display_name']}  \\n"
                    f"**Grouped CV accuracy:** {summary_metrics['cv_accuracy_mean']:.4f}  \\n"
                    f"**Grouped CV macro F1:** {summary_metrics['cv_f1_macro_mean']:.4f}  \\n"
                    f"**Held-out test accuracy:** {summary_metrics['test_accuracy']:.4f}  \\n"
                    f"**Held-out test macro F1:** {summary_metrics['test_f1_macro']:.4f}  \\n"
                    f"**Critical recall:** {summary_metrics['critical_recall']:.4f}  \\n"
                    f"**Critical false negatives:** {summary_metrics['critical_false_negative_rows']}"
                )
                display(Markdown(model_markdown))

                display(Markdown("### Classification Report"))
                display(classification_report_df)
                display(Image(filename=str(FIGURES_DIR / "week3_sentiment_confusion_matrix.png")))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Feature Inspection

                For linear models, the highest-weighted TF-IDF features help verify that `Critical` predictions are tied to genuinely urgent language rather than label leakage.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                top_features_df = pd.read_csv(METRICS_DIR / "week3_sentiment_top_features.csv")
                display(top_features_df.head(30))
                top_feature_plot = FIGURES_DIR / "week3_sentiment_top_features.png"
                if top_feature_plot.exists():
                    display(Image(filename=str(top_feature_plot)))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Urgency Scoring

                Week 3 adds an operational urgency score:
                - base score comes from the sentiment probability distribution
                - `Critical` receives the highest weight and floor
                - explicit hazard language such as `fire`, `shock`, `flood`, `accident`, or `unsafe` applies a capped score boost
                - final queue labels are `low`, `medium`, `high`, and `immediate`
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                urgency_summary_df = pd.read_csv(METRICS_DIR / "week3_urgency_queue_summary.csv")
                critical_false_negatives_df = pd.read_csv(METRICS_DIR / "week3_critical_false_negatives.csv")

                urgency_markdown = (
                    f"**Mean urgency score on test set:** {summary_metrics['mean_urgency_score']:.2f}  \\n"
                    f"**Highest urgency score on test set:** {summary_metrics['max_urgency_score']}  \\n"
                    f"**Critical complaints scored high or immediate:** {summary_metrics['critical_high_or_immediate_rate']:.4f}  \\n"
                    f"**Transformer recommendation:** {summary_metrics['transformer_recommendation']}"
                )
                display(Markdown(urgency_markdown))
                display(urgency_summary_df)
                display(Image(filename=str(FIGURES_DIR / "week3_urgency_queue_distribution.png")))
                display(Markdown("### Critical False Negatives"))
                display(critical_false_negatives_df.head(20))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Inference Examples

                These sample predictions use the saved Week 3 sentiment artifact and the same urgency-scoring rules used during evaluation.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                sample_complaints = [
                    "Transformer blasted at Rajkot Junction Area causing fire risk. Burning smell in entire area. Residents scared. Send emergency team urgently.",
                    "Garbage not collected at Bhatar for 10+ days. Massive pile building up. Mosquitoes breeding everywhere. Risk of dengue outbreak.",
                    "Streetlights are working again after yesterday's repair. Thank you for resolving it quickly.",
                    "Water supply has been irregular for two days and residents are worried, but there is no immediate safety risk.",
                ]

                inference_rows = [predict_sentiment(text) for text in sample_complaints]
                display(pd.DataFrame(inference_rows))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Week 3 Conclusion

                Week 3 is complete once the sentiment classifier is reproducible, evaluated with grouped splitting, saved as a model artifact, and paired with an explainable urgency-scoring layer.

                **Ready for Week 4**
                - a reusable sentiment model is available
                - the urgency-score formula is documented and testable
                - false negatives for `Critical` complaints are explicitly inspectable
                - the saved inference helpers can be exposed through the final API
                """
            ).strip()
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.x",
        },
    }
    return nb


def write_notebook() -> None:
    notebook = build_notebook()
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as file:
        nbf.write(notebook, file)


def execute_notebook() -> None:
    with NOTEBOOK_PATH.open("r", encoding="utf-8") as file:
        notebook = nbf.read(file, as_version=4)

    if os.name == "nt":
        if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

        import jupyter_core.paths as jupyter_paths

        # OneDrive-backed folders can reject Windows ACL updates during automated kernel startup.
        # The notebook still runs correctly if we skip that permission hardening for this local build.
        jupyter_paths.win32_restrict_file_to_user = lambda *args, **kwargs: None

    executor = ExecutePreprocessor(timeout=3600, kernel_name="python3")
    executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})

    with NOTEBOOK_PATH.open("w", encoding="utf-8") as file:
        nbf.write(notebook, file)


def write_summary() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    figure_paths = [
        metrics["baseline_figure_path"],
        metrics["confusion_figure_path"],
        metrics["top_features_figure_path"],
        metrics["urgency_figure_path"],
    ]
    figure_lines = "\n".join(f"- `{path}`" for path in figure_paths if path)

    summary = (
        f"# Week 3 Execution Summary\n\n"
        f"Generated on `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`.\n\n"
        "## Completion Status\n\n"
        "Week 3 has been implemented and executed successfully. The project now includes:\n"
        "- a reusable sentiment-classification training pipeline\n"
        "- grouped train/test splitting to prevent duplicate-text leakage\n"
        "- baseline model comparison with macro F1 and Critical recall tracking\n"
        "- a saved sentiment model artifact\n"
        "- an explainable urgency score and operational queue label\n\n"
        "## Dataset Used For Modeling\n\n"
        f"- Raw rows from Week 1 output: `{metrics['dataset_rows_raw']:,}`\n"
        f"- Deduplicated rows used for Week 3 training: `{metrics['dataset_rows_deduplicated']:,}`\n"
        f"- Duplicate rows removed before training: `{metrics['duplicate_rows_removed']:,}`\n"
        f"- Training rows: `{metrics['train_rows']:,}`\n"
        f"- Test rows: `{metrics['test_rows']:,}`\n\n"
        "## Best Model\n\n"
        f"- Selected model: `{metrics['best_model_display_name']}`\n"
        f"- Grouped cross-validated accuracy: `{metrics['cv_accuracy_mean']:.4f}`\n"
        f"- Grouped cross-validated macro F1: `{metrics['cv_f1_macro_mean']:.4f}`\n"
        f"- Held-out test accuracy: `{metrics['test_accuracy']:.4f}`\n"
        f"- Held-out test macro F1: `{metrics['test_f1_macro']:.4f}`\n"
        f"- Critical recall: `{metrics['critical_recall']:.4f}`\n"
        f"- Critical false negatives: `{metrics['critical_false_negative_rows']}`\n\n"
        "## Urgency Scoring\n\n"
        "- The urgency score uses sentiment probabilities plus capped boosts for explicit hazard language.\n"
        f"- Mean urgency score on the held-out test set: `{metrics['mean_urgency_score']:.2f}`\n"
        f"- Highest urgency score on the held-out test set: `{metrics['max_urgency_score']}`\n"
        f"- Share of Critical complaints mapped to high or immediate queues: `{metrics['critical_high_or_immediate_rate']:.4f}`\n"
        f"- {metrics['transformer_recommendation']}\n\n"
        "## Interpretation\n\n"
        f"- {metrics['dataset_note']}\n"
        "- The saved Week 3 artifact is ready for downstream inference and API integration.\n"
        "- Because the dataset is templated, the reported metrics are useful for milestone completion but may still overestimate performance on messier real complaints.\n\n"
        "## Generated Artifacts\n\n"
        f"- Notebook: `{NOTEBOOK_PATH}`\n"
        f"- Model artifact: `{metrics['model_path']}`\n"
        f"- Model metadata: `{metrics['model_metadata_path']}`\n"
        f"- Baseline results: `{metrics['baseline_results_path']}`\n"
        f"- Classification report: `{metrics['classification_report_path']}`\n"
        f"- Test predictions: `{metrics['predictions_path']}`\n"
        f"- Top features: `{metrics['top_features_path']}`\n"
        f"- Critical false negatives: `{metrics['critical_false_negatives_path']}`\n"
        f"- Urgency queue summary: `{metrics['urgency_summary_path']}`\n"
        "- Figures:\n"
        f"{figure_lines}\n"
    )

    SUMMARY_PATH.write_text(summary + "\n", encoding="utf-8")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    run_training_pipeline()
    write_notebook()
    previous_runtime_dir = os.environ.get("JUPYTER_RUNTIME_DIR")
    previous_ipython_dir = os.environ.get("IPYTHONDIR")
    with tempfile.TemporaryDirectory(prefix="week3_jupyter_runtime_") as runtime_dir, tempfile.TemporaryDirectory(
        prefix="week3_ipython_"
    ) as ipython_dir:
        os.environ["JUPYTER_RUNTIME_DIR"] = runtime_dir
        os.environ["IPYTHONDIR"] = ipython_dir
        try:
            execute_notebook()
        finally:
            if previous_runtime_dir is None:
                os.environ.pop("JUPYTER_RUNTIME_DIR", None)
            else:
                os.environ["JUPYTER_RUNTIME_DIR"] = previous_runtime_dir

            if previous_ipython_dir is None:
                os.environ.pop("IPYTHONDIR", None)
            else:
                os.environ["IPYTHONDIR"] = previous_ipython_dir
    write_summary()

    print(f"Notebook written and executed: {NOTEBOOK_PATH}")
    print(f"Summary written: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
