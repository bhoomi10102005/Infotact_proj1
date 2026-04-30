from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.data_prep import SENTIMENT_LABEL_MAP, clean_text, load_sentiment_training_frame
from src.inference import predict_sentiment
from src.train_sentiment import split_train_test
from src.urgency import score_urgency


ROOT = Path(__file__).resolve().parents[1]
WEEK3_NOTEBOOK_PATH = ROOT / "week3_sentiment_modeling.ipynb"
WEEK3_METRICS_PATH = ROOT / "docs" / "week3_metrics.json"
WEEK3_SUMMARY_PATH = ROOT / "docs" / "week3_summary.md"
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
MODEL_METADATA_PATH = ROOT / "models" / "sentiment_metadata.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestWeek3Implementation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.week3_metrics = load_json(WEEK3_METRICS_PATH)
        cls.week3_notebook = load_notebook(WEEK3_NOTEBOOK_PATH)
        cls.model_metadata = load_json(MODEL_METADATA_PATH)
        cls.baselines_df = pd.read_csv(ROOT / "reports" / "metrics" / "week3_sentiment_baseline_results.csv")
        cls.classification_df = pd.read_csv(ROOT / "reports" / "metrics" / "week3_sentiment_classification_report.csv")
        cls.predictions_df = pd.read_csv(ROOT / "reports" / "metrics" / "week3_sentiment_test_predictions.csv")
        cls.top_features_df = pd.read_csv(ROOT / "reports" / "metrics" / "week3_sentiment_top_features.csv")
        cls.urgency_summary_df = pd.read_csv(ROOT / "reports" / "metrics" / "week3_urgency_queue_summary.csv")
        cls.critical_false_negatives_df = pd.read_csv(ROOT / "reports" / "metrics" / "week3_critical_false_negatives.csv")
        cls.training_df = load_sentiment_training_frame()
        cls.artifact = joblib.load(MODEL_PATH)

    def test_week3_required_files_exist(self) -> None:
        required_paths = [
            WEEK3_NOTEBOOK_PATH,
            WEEK3_METRICS_PATH,
            WEEK3_SUMMARY_PATH,
            MODEL_PATH,
            MODEL_METADATA_PATH,
            ROOT / "reports" / "metrics" / "week3_sentiment_baseline_results.csv",
            ROOT / "reports" / "metrics" / "week3_sentiment_classification_report.csv",
            ROOT / "reports" / "metrics" / "week3_sentiment_test_predictions.csv",
            ROOT / "reports" / "metrics" / "week3_sentiment_top_features.csv",
            ROOT / "reports" / "metrics" / "week3_critical_false_negatives.csv",
            ROOT / "reports" / "metrics" / "week3_urgency_queue_summary.csv",
            ROOT / "reports" / "figures" / "week3_sentiment_baseline_comparison.png",
            ROOT / "reports" / "figures" / "week3_sentiment_confusion_matrix.png",
            ROOT / "reports" / "figures" / "week3_sentiment_top_features.png",
            ROOT / "reports" / "figures" / "week3_urgency_queue_distribution.png",
        ]
        for path in required_paths:
            self.assertTrue(path.exists(), f"Missing Week 3 artifact: {path}")

    def test_split_is_group_safe(self) -> None:
        train_df, test_df = split_train_test(self.training_df)
        train_groups = set(train_df["text"])
        test_groups = set(test_df["text"])
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertEqual(len(train_df) + len(test_df), len(self.training_df))

    def test_week3_metrics_match_saved_reports(self) -> None:
        self.assertEqual(self.week3_metrics["dataset_rows_deduplicated"], len(self.training_df))
        self.assertEqual(self.week3_metrics["train_rows"] + self.week3_metrics["test_rows"], len(self.training_df))
        self.assertEqual(self.week3_metrics["misclassified_rows"], int((~self.predictions_df["is_correct"]).sum()))
        self.assertEqual(self.week3_metrics["critical_false_negative_rows"], len(self.critical_false_negatives_df))
        self.assertEqual(self.week3_metrics["best_model_name"], self.baselines_df.iloc[0]["model_name"])
        self.assertEqual(self.week3_metrics["best_model_display_name"], self.baselines_df.iloc[0]["display_name"])

    def test_saved_model_metadata_is_consistent(self) -> None:
        self.assertEqual(self.model_metadata["best_model_name"], self.week3_metrics["best_model_name"])
        self.assertEqual(self.model_metadata["dataset_rows_deduplicated"], self.week3_metrics["dataset_rows_deduplicated"])
        self.assertEqual(self.model_metadata["grouped_split_column"], "text")
        self.assertEqual(self.model_metadata["input_feature"], "clean_text")
        self.assertEqual(self.model_metadata["target"], "sentiment_text")
        self.assertEqual(self.model_metadata["target_label_mapping"], SENTIMENT_LABEL_MAP)
        self.assertEqual(set(self.model_metadata["sentiment_labels"]), set(self.training_df["sentiment_text"].unique()))

    def test_week3_notebook_is_executed_without_errors(self) -> None:
        markdown_cells = sum(1 for cell in self.week3_notebook["cells"] if cell["cell_type"] == "markdown")
        code_cells = sum(1 for cell in self.week3_notebook["cells"] if cell["cell_type"] == "code")
        error_cells = sum(
            1
            for cell in self.week3_notebook["cells"]
            if any(output.get("output_type") == "error" for output in cell.get("outputs", []))
        )
        self.assertGreaterEqual(markdown_cells, 7)
        self.assertGreaterEqual(code_cells, 7)
        self.assertEqual(error_cells, 0)

    def test_sentiment_inference_on_clear_cases(self) -> None:
        cases = [
            (
                "Transformer blasted at Rajkot Junction Area causing fire risk. Burning smell in entire area. Residents scared. Send emergency team urgently.",
                "Critical",
            ),
            (
                "Water leakage from main pipeline near Zundal. Visible wastage for 10 days. Road also getting damaged. Repair pending.",
                "Negative",
            ),
            (
                "Requesting planned power outage schedule for Tagore Road for upcoming maintenance work.",
                "Neutral",
            ),
            (
                "New transformer installed at Vejalpur. Voltage completely stabilized. Great improvement after years of complaints.",
                "Positive",
            ),
        ]
        for text, expected in cases:
            prediction = predict_sentiment(text)
            self.assertEqual(prediction["predicted_sentiment"], expected)
            self.assertIn("clean_text", prediction)
            self.assertIn("urgency_score", prediction)
            self.assertIn("urgency_queue", prediction)

        critical_prediction = predict_sentiment(cases[0][0])
        self.assertEqual(critical_prediction["urgency_queue"], "immediate")
        self.assertIn("fire", critical_prediction["hazard_terms"])

    def test_saved_model_can_predict_directly(self) -> None:
        model = self.artifact["model"]
        prediction = model.predict(
            [
                clean_text(
                    "Road near Sachin GIDC hospital completely broken. Ambulances facing difficulty. Patients at risk. This is a life or death matter."
                )
            ]
        )[0]
        self.assertEqual(prediction, "Critical")

    def test_week3_reports_have_expected_content(self) -> None:
        self.assertEqual(self.baselines_df.shape[0], 4)
        self.assertIn("accuracy", self.classification_df["label"].values)
        self.assertFalse(self.top_features_df.empty)
        self.assertFalse(self.urgency_summary_df.empty)
        self.assertIn("predicted_sentiment", self.predictions_df.columns)
        self.assertIn("urgency_score", self.predictions_df.columns)
        self.assertIn("urgency_queue", self.predictions_df.columns)
        self.assertLessEqual(self.predictions_df["hazard_boost"].max(), 30)

    def test_hazard_language_increases_urgency(self) -> None:
        probability_map = {
            "Critical": 0.20,
            "Negative": 0.30,
            "Neutral": 0.30,
            "Positive": 0.20,
        }
        plain = score_urgency(probability_map, "Neutral", "Road repair is pending for routine maintenance.")
        hazardous = score_urgency(
            probability_map,
            "Neutral",
            "Road collapsed and there is fire hazard. Emergency help is needed immediately.",
        )
        self.assertGreater(hazardous["urgency_score"], plain["urgency_score"])
        self.assertIn("collapsed", hazardous["hazard_terms"])
        self.assertIn("fire", hazardous["hazard_terms"])

    def test_week3_summary_mentions_core_findings(self) -> None:
        summary = WEEK3_SUMMARY_PATH.read_text(encoding="utf-8")
        for snippet in [
            "grouped train/test splitting",
            "Critical recall",
            "urgency score",
            "sentiment model artifact",
            "transformer experiment is not required",
        ]:
            self.assertIn(snippet, summary)


if __name__ == "__main__":
    unittest.main()
