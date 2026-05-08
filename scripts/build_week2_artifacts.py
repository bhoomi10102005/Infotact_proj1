from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train_department import DOCS_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR  # noqa: E402
from src.train_department import run_training_pipeline  # noqa: E402


NOTEBOOK_PATH = ROOT / "week2_department_modeling.ipynb"
SUMMARY_PATH = DOCS_DIR / "week2_summary.md"
METRICS_PATH = DOCS_DIR / "week2_metrics.json"
JUPYTER_RUNTIME_DIR = ROOT / ".jupyter_runtime"
IPYTHON_DIR = ROOT / ".ipython"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                # Week 2 - Topic Modeling and Department Categorization

                This notebook implements the Week 2 milestone for the grievance analysis system. The goal is to route each complaint to the correct government department using classical NLP baselines and a leakage-safe evaluation setup.

                **Week 2 goals**
                - reuse the Week 1 cleaned complaint text
                - create a grouped train/test split that keeps duplicate texts together
                - compare multiple baseline classifiers
                - save the best department-routing model
                - document evaluation results and modeling risks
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

                from src.inference import predict_department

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

                The Week 2 builder runs the full department-classification pipeline before executing this notebook. That pipeline:
                - loads the Week 1 processed dataset
                - removes exact duplicate `text + department` rows for training efficiency
                - evaluates multiple grouped baselines
                - fits the best model
                - saves metrics, figures, and the serialized model
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                summary_metrics = json.loads((DOCS_DIR / "week2_metrics.json").read_text(encoding="utf-8"))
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

                Week 2 intentionally avoids train/test leakage caused by repeated complaint texts. The dataset contains many exact duplicate complaint sentences, so random splitting would overstate model quality.

                In this implementation:
                - the model trains on `clean_text`
                - exact duplicate `text + department` rows are removed before training
                - grouped splitting uses the original `text` field as the grouping key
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
                - TF-IDF word n-grams + Linear SVM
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
                baseline_results = pd.read_csv(METRICS_DIR / "week2_department_baseline_results.csv")
                display(baseline_results)
                display(Image(filename=str(FIGURES_DIR / "week2_department_baseline_comparison.png")))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Test Set Evaluation

                After selecting the best baseline by grouped cross-validated macro F1, the chosen model is retrained on the training split and evaluated on the held-out test split.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                classification_report_df = pd.read_csv(METRICS_DIR / "week2_department_classification_report.csv")
                predictions_df = pd.read_csv(METRICS_DIR / "week2_department_test_predictions.csv")

                model_markdown = (
                    f"**Best model:** {summary_metrics['best_model_display_name']}  \\n"
                    f"**Grouped CV accuracy:** {summary_metrics['cv_accuracy_mean']:.4f}  \\n"
                    f"**Grouped CV macro F1:** {summary_metrics['cv_f1_macro_mean']:.4f}  \\n"
                    f"**Test accuracy:** {summary_metrics['test_accuracy']:.4f}  \\n"
                    f"**Test macro F1:** {summary_metrics['test_f1_macro']:.4f}  \\n"
                    f"**Misclassified test rows:** {summary_metrics['misclassified_rows']}"
                )
                display(Markdown(model_markdown))

                display(Markdown("### Classification Report"))
                display(classification_report_df)
                display(Image(filename=str(FIGURES_DIR / "week2_department_confusion_matrix.png")))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Feature Inspection

                For linear models, the highest-weighted TF-IDF features provide a quick sanity check on why the classifier is making routing decisions.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                top_features_df = pd.read_csv(METRICS_DIR / "week2_department_top_features.csv")
                display(top_features_df.head(30))
                top_feature_plot = FIGURES_DIR / "week2_department_top_features.png"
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
                ## Inference Examples

                These sample predictions use the saved department model artifact.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                sample_complaints = [
                    "Streetlights are not working near our colony entrance and the road is completely dark at night.",
                    "Garbage has not been collected for four days and stray dogs are tearing open the waste bags.",
                    "Water supply has stopped since yesterday morning and residents have no drinking water left.",
                    "Bus stop shelter is broken and commuters are standing in the sun for long hours.",
                ]

                inference_rows = [predict_department(text) for text in sample_complaints]
                display(pd.DataFrame(inference_rows))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Week 2 Conclusion

                Week 2 is complete once the department classifier is reproducible, evaluated with grouped splitting, saved as a model artifact, and documented with both metrics and modeling caveats.

                **Ready for Week 3**
                - a reusable department-routing model is available
                - the evaluation pipeline is saved under `src/train_department.py`
                - grouped splitting is now part of the project workflow
                - the same structure can be reused for sentiment modeling and urgency scoring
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
    ]
    figure_lines = "\n".join(f"- `{path}`" for path in figure_paths if path)

    summary = (
        f"# Week 2 Execution Summary\n\n"
        f"Generated on `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`.\n\n"
        "## Completion Status\n\n"
        "Week 2 has been implemented and executed successfully. The project now includes:\n"
        "- a reusable department-classification training pipeline\n"
        "- grouped train/test splitting to prevent duplicate-text leakage\n"
        "- baseline model comparison with cross-validation\n"
        "- a saved department model artifact\n"
        "- evaluation reports, figures, and sample inference outputs\n\n"
        "## Dataset Used For Modeling\n\n"
        f"- Raw rows from Week 1 output: `{metrics['dataset_rows_raw']:,}`\n"
        f"- Deduplicated rows used for Week 2 training: `{metrics['dataset_rows_deduplicated']:,}`\n"
        f"- Duplicate rows removed before training: `{metrics['duplicate_rows_removed']:,}`\n"
        f"- Training rows: `{metrics['train_rows']:,}`\n"
        f"- Test rows: `{metrics['test_rows']:,}`\n\n"
        "## Best Model\n\n"
        f"- Selected model: `{metrics['best_model_display_name']}`\n"
        f"- Grouped cross-validated accuracy: `{metrics['cv_accuracy_mean']:.4f}`\n"
        f"- Grouped cross-validated macro F1: `{metrics['cv_f1_macro_mean']:.4f}`\n"
        f"- Held-out test accuracy: `{metrics['test_accuracy']:.4f}`\n"
        f"- Held-out test macro F1: `{metrics['test_f1_macro']:.4f}`\n"
        f"- Misclassified test rows: `{metrics['misclassified_rows']}`\n\n"
        "## Interpretation\n\n"
        f"- {metrics['dataset_note']}\n"
        "- The evaluation is still useful as a reproducible Week 2 baseline, but these near-ceiling metrics should not be treated as a realistic estimate for noisier citizen complaints.\n"
        "- The saved model is ready for integration into later API work and can already be used for single-text department prediction.\n\n"
        "## Generated Artifacts\n\n"
        f"- Notebook: `{NOTEBOOK_PATH}`\n"
        f"- Model artifact: `{metrics['model_path']}`\n"
        f"- Model metadata: `{metrics['model_metadata_path']}`\n"
        f"- Baseline results: `{metrics['baseline_results_path']}`\n"
        f"- Classification report: `{metrics['classification_report_path']}`\n"
        f"- Test predictions: `{metrics['predictions_path']}`\n"
        f"- Top features: `{metrics['top_features_path']}`\n"
        "- Figures:\n"
        f"{figure_lines}\n"
    )

    SUMMARY_PATH.write_text(summary + "\n", encoding="utf-8")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    JUPYTER_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    IPYTHON_DIR.mkdir(parents=True, exist_ok=True)

    os.environ["JUPYTER_RUNTIME_DIR"] = str(JUPYTER_RUNTIME_DIR)
    os.environ["IPYTHONDIR"] = str(IPYTHON_DIR)

    run_training_pipeline()
    write_notebook()
    execute_notebook()
    write_summary()

    print(f"Notebook written and executed: {NOTEBOOK_PATH}")
    print(f"Summary written: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
 