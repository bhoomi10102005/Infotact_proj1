from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from scripts.build_final_evaluation_package import (
    FINAL_DEPARTMENT_CONFUSION_PATH,
    FINAL_DEPARTMENT_REPORT_PATH,
    FINAL_LIMITATIONS_PATH,
    FINAL_MANIFEST_PATH,
    FINAL_SAMPLE_PREDICTIONS_PATH,
    FINAL_SENTIMENT_CONFUSION_PATH,
    FINAL_SENTIMENT_REPORT_PATH,
    build_final_evaluation_package,
)


class TestFinalEvaluationPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = build_final_evaluation_package()

    def test_final_artifacts_exist_under_reports_metrics(self) -> None:
        expected_paths = [
            FINAL_DEPARTMENT_REPORT_PATH,
            FINAL_DEPARTMENT_CONFUSION_PATH,
            FINAL_SENTIMENT_REPORT_PATH,
            FINAL_SENTIMENT_CONFUSION_PATH,
            FINAL_SAMPLE_PREDICTIONS_PATH,
            FINAL_LIMITATIONS_PATH,
            FINAL_MANIFEST_PATH,
        ]
        for path in expected_paths:
            with self.subTest(path=path):
                self.assertTrue(path.exists())
                self.assertIn(str(Path("reports") / "metrics"), str(path))

    def test_final_confusion_matrices_have_expected_shapes(self) -> None:
        department_matrix = pd.read_csv(FINAL_DEPARTMENT_CONFUSION_PATH, index_col=0)
        sentiment_matrix = pd.read_csv(FINAL_SENTIMENT_CONFUSION_PATH, index_col=0)

        self.assertEqual(department_matrix.shape, (5, 5))
        self.assertEqual(sentiment_matrix.shape, (4, 4))
        self.assertEqual(int(department_matrix.to_numpy().sum()), 4334)
        self.assertEqual(int(sentiment_matrix.to_numpy().sum()), 4334)

    def test_final_classification_reports_are_saved(self) -> None:
        department_report = pd.read_csv(FINAL_DEPARTMENT_REPORT_PATH)
        sentiment_report = pd.read_csv(FINAL_SENTIMENT_REPORT_PATH)

        self.assertIn("accuracy", department_report["label"].values)
        self.assertIn("macro avg", department_report["label"].values)
        self.assertIn("accuracy", sentiment_report["label"].values)
        self.assertIn("Critical", sentiment_report["label"].values)

    def test_final_sample_predictions_cover_demo_cases(self) -> None:
        sample_predictions = pd.read_csv(FINAL_SAMPLE_PREDICTIONS_PATH)

        self.assertEqual(len(sample_predictions), 5)
        self.assertIn("predicted_department", sample_predictions.columns)
        self.assertIn("predicted_sentiment", sample_predictions.columns)
        self.assertIn("urgency_score", sample_predictions.columns)
        self.assertIn("urgency_queue", sample_predictions.columns)
        self.assertTrue(sample_predictions["urgency_score"].between(0, 100).all())
        self.assertIn("Electricity", set(sample_predictions["predicted_department"]))

    def test_final_limitations_include_required_risks(self) -> None:
        limitations = FINAL_LIMITATIONS_PATH.read_text(encoding="utf-8")
        for snippet in [
            "Duplicate complaint text risk",
            "Templated dataset risk",
            "Noisy priority labels",
            "Urgency is decision support",
            "not a verified emergency detector",
        ]:
            self.assertIn(snippet, limitations)

    def test_manifest_references_final_artifacts_and_limitations(self) -> None:
        manifest = json.loads(FINAL_MANIFEST_PATH.read_text(encoding="utf-8"))

        self.assertEqual(manifest["artifact_shapes"]["sample_prediction_rows"], 5)
        self.assertEqual(manifest["artifact_shapes"]["department_confusion_shape"], [5, 5])
        self.assertEqual(manifest["artifact_shapes"]["sentiment_confusion_shape"], [4, 4])
        self.assertEqual(len(manifest["limitations"]), 4)
        self.assertIn("sample_predictions", manifest["final_artifacts"])


if __name__ == "__main__":
    unittest.main()
