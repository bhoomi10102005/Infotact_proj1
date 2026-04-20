from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.data_prep import clean_text, load_department_training_frame, load_processed_grievances
from src.inference import predict_department
from src.train_department import split_train_test


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "real_grievance_v2.csv"
PROCESSED_DATA_PATH = ROOT / "data" / "processed" / "grievances_week1_cleaned.csv"
WEEK1_NOTEBOOK_PATH = ROOT / "week1.ipynb"
WEEK2_NOTEBOOK_PATH = ROOT / "week2_department_modeling.ipynb"
WEEK1_METRICS_PATH = ROOT / "docs" / "week1_metrics.json"
WEEK2_METRICS_PATH = ROOT / "docs" / "week2_metrics.json"
WEEK1_SUMMARY_PATH = ROOT / "docs" / "week1_summary.md"
WEEK2_SUMMARY_PATH = ROOT / "docs" / "week2_summary.md"
MODEL_PATH = ROOT / "models" / "department_pipeline.joblib"
MODEL_METADATA_PATH = ROOT / "models" / "department_metadata.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestWeek1Implementation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = pd.read_csv(RAW_DATA_PATH)
        cls.processed_df = pd.read_csv(PROCESSED_DATA_PATH)
        cls.week1_metrics = load_json(WEEK1_METRICS_PATH)
        cls.week1_notebook = load_notebook(WEEK1_NOTEBOOK_PATH)

    def test_week1_required_files_exist(self) -> None:
        required_paths = [
            PROCESSED_DATA_PATH,
            WEEK1_NOTEBOOK_PATH,
            WEEK1_METRICS_PATH,
            WEEK1_SUMMARY_PATH,
            ROOT / "reports" / "figures" / "week1_distribution_dashboard.png",
            ROOT / "reports" / "figures" / "week1_ngram_analysis.png",
            ROOT / "reports" / "figures" / "week1_resolution_analysis.png",
            ROOT / "reports" / "figures" / "week1_wordcloud_overall.png",
            ROOT / "reports" / "figures" / "week1_wordcloud_by_department.png",
        ]
        for path in required_paths:
            self.assertTrue(path.exists(), f"Missing Week 1 artifact: {path}")

    def test_processed_dataset_matches_raw_row_count(self) -> None:
        self.assertEqual(len(self.raw_df), len(self.processed_df))
        self.assertEqual(self.week1_metrics["rows"], len(self.raw_df))
        self.assertEqual(self.week1_metrics["raw_columns"], len(self.raw_df.columns))
        self.assertEqual(self.week1_metrics["processed_columns"], len(self.processed_df.columns))

    def test_processed_dataset_contains_week1_features(self) -> None:
        expected_columns = {"clean_text", "text_word_count", "clean_word_count"}
        self.assertTrue(expected_columns.issubset(self.processed_df.columns))
        self.assertFalse(self.processed_df["clean_text"].isna().any())
        self.assertGreater((self.processed_df["clean_text"].str.len() > 0).mean(), 0.99)

    def test_clean_text_preserves_negation_signals(self) -> None:
        text = "No water supply in our area and not a single tanker has come."
        cleaned = clean_text(text)
        self.assertIn("no", cleaned.split())
        self.assertIn("not", cleaned.split())
        self.assertIn("water", cleaned.split())
        self.assertNotIn("and", cleaned.split())

    def test_week1_metrics_are_consistent_with_dataset(self) -> None:
        duplicate_id_rows = int(self.raw_df["id"].duplicated().sum())
        duplicate_text_rows = int(self.raw_df["text"].duplicated().sum())
        unique_texts = int(self.raw_df["text"].nunique())
        self.assertEqual(self.week1_metrics["duplicate_id_rows"], duplicate_id_rows)
        self.assertEqual(self.week1_metrics["duplicate_text_rows"], duplicate_text_rows)
        self.assertEqual(self.week1_metrics["unique_texts"], unique_texts)

    def test_week1_notebook_is_executed_without_errors(self) -> None:
        markdown_cells = sum(1 for cell in self.week1_notebook["cells"] if cell["cell_type"] == "markdown")
        code_cells = sum(1 for cell in self.week1_notebook["cells"] if cell["cell_type"] == "code")
        error_cells = sum(
            1
            for cell in self.week1_notebook["cells"]
            if any(output.get("output_type") == "error" for output in cell.get("outputs", []))
        )
        self.assertGreaterEqual(markdown_cells, 6)
        self.assertGreaterEqual(code_cells, 8)
        self.assertEqual(error_cells, 0)

    def test_week1_summary_mentions_core_findings(self) -> None:
        summary = WEEK1_SUMMARY_PATH.read_text(encoding="utf-8")
        for snippet in [
            "Week 1 has been executed",
            "Duplicate text rows",
            "Negative",
            "Critical",
            "Roads",
        ]:
            self.assertIn(snippet, summary)


class TestWeek2Implementation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.week2_metrics = load_json(WEEK2_METRICS_PATH)
        cls.week2_notebook = load_notebook(WEEK2_NOTEBOOK_PATH)
        cls.model_metadata = load_json(MODEL_METADATA_PATH)
        cls.baselines_df = pd.read_csv(ROOT / "reports" / "metrics" / "week2_department_baseline_results.csv")
        cls.classification_df = pd.read_csv(ROOT / "reports" / "metrics" / "week2_department_classification_report.csv")
        cls.predictions_df = pd.read_csv(ROOT / "reports" / "metrics" / "week2_department_test_predictions.csv")
        cls.top_features_df = pd.read_csv(ROOT / "reports" / "metrics" / "week2_department_top_features.csv")
        cls.training_df = load_department_training_frame()
        cls.artifact = joblib.load(MODEL_PATH)

    def test_week2_required_files_exist(self) -> None:
        required_paths = [
            WEEK2_NOTEBOOK_PATH,
            WEEK2_METRICS_PATH,
            WEEK2_SUMMARY_PATH,
            MODEL_PATH,
            MODEL_METADATA_PATH,
            ROOT / "reports" / "metrics" / "week2_department_baseline_results.csv",
            ROOT / "reports" / "metrics" / "week2_department_classification_report.csv",
            ROOT / "reports" / "metrics" / "week2_department_test_predictions.csv",
            ROOT / "reports" / "metrics" / "week2_department_top_features.csv",
            ROOT / "reports" / "figures" / "week2_department_baseline_comparison.png",
            ROOT / "reports" / "figures" / "week2_department_confusion_matrix.png",
            ROOT / "reports" / "figures" / "week2_department_top_features.png",
        ]
        for path in required_paths:
            self.assertTrue(path.exists(), f"Missing Week 2 artifact: {path}")

    def test_split_is_group_safe(self) -> None:
        train_df, test_df = split_train_test(self.training_df)
        train_groups = set(train_df["text"])
        test_groups = set(test_df["text"])
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertEqual(len(train_df) + len(test_df), len(self.training_df))

    def test_week2_metrics_match_saved_reports(self) -> None:
        self.assertEqual(self.week2_metrics["dataset_rows_deduplicated"], len(self.training_df))
        self.assertEqual(self.week2_metrics["train_rows"] + self.week2_metrics["test_rows"], len(self.training_df))
        self.assertEqual(self.week2_metrics["misclassified_rows"], int((~self.predictions_df["is_correct"]).sum()))
        self.assertEqual(self.week2_metrics["best_model_name"], self.baselines_df.iloc[0]["model_name"])
        self.assertEqual(self.week2_metrics["best_model_display_name"], self.baselines_df.iloc[0]["display_name"])

    def test_saved_model_metadata_is_consistent(self) -> None:
        self.assertEqual(self.model_metadata["best_model_name"], self.week2_metrics["best_model_name"])
        self.assertEqual(self.model_metadata["dataset_rows_deduplicated"], self.week2_metrics["dataset_rows_deduplicated"])
        self.assertEqual(self.model_metadata["grouped_split_column"], "text")
        self.assertEqual(self.model_metadata["input_feature"], "clean_text")
        self.assertEqual(set(self.model_metadata["department_labels"]), set(self.training_df["department"].unique()))

    def test_week2_notebook_is_executed_without_errors(self) -> None:
        markdown_cells = sum(1 for cell in self.week2_notebook["cells"] if cell["cell_type"] == "markdown")
        code_cells = sum(1 for cell in self.week2_notebook["cells"] if cell["cell_type"] == "code")
        error_cells = sum(
            1
            for cell in self.week2_notebook["cells"]
            if any(output.get("output_type") == "error" for output in cell.get("outputs", []))
        )
        self.assertGreaterEqual(markdown_cells, 6)
        self.assertGreaterEqual(code_cells, 6)
        self.assertEqual(error_cells, 0)

    def test_department_inference_on_clear_cases(self) -> None:
        cases = [
            ("There is no water supply in our colony since morning.", "Water"),
            ("Garbage has not been collected near the market for 3 days.", "Sanitation"),
            ("The road has deep potholes and vehicles keep slipping.", "Roads"),
            ("Bus service is unavailable after 10 PM in our area.", "Transport"),
            ("Power outage and electric wires are sparking near the junction.", "Electricity"),
        ]
        for text, expected in cases:
            prediction = predict_department(text)
            self.assertEqual(prediction["predicted_department"], expected)
            self.assertIn("clean_text", prediction)

    def test_saved_model_can_predict_directly(self) -> None:
        model = self.artifact["model"]
        prediction = model.predict([clean_text("No water supply for two days in our society.")])[0]
        self.assertEqual(prediction, "Water")

    def test_week2_reports_have_expected_content(self) -> None:
        self.assertEqual(self.baselines_df.shape[0], 4)
        self.assertIn("accuracy", self.classification_df["label"].values)
        self.assertFalse(self.top_features_df.empty)
        self.assertIn("predicted_department", self.predictions_df.columns)

    def test_week2_summary_mentions_modeling_caveat(self) -> None:
        summary = WEEK2_SUMMARY_PATH.read_text(encoding="utf-8")
        for snippet in [
            "grouped train/test splitting",
            "perfect",
            "real-world generalization may be lower",
            "department model artifact",
        ]:
            self.assertIn(snippet, summary)


if __name__ == "__main__":
    unittest.main()
