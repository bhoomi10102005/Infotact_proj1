from __future__ import annotations

import unittest

from src.data_prep import clean_text
from src.inference import predict_complaint, validate_complaint_text


class TestCombinedInferenceContract(unittest.TestCase):
    def test_predict_complaint_returns_combined_response(self) -> None:
        text = (
            "Power outage and electric wires are sparking near the junction. "
            "Residents report fire risk and need emergency repair."
        )

        prediction = predict_complaint(text)

        expected_keys = {
            "raw_text",
            "clean_text",
            "predicted_department",
            "department_confidence",
            "department_scores",
            "predicted_sentiment",
            "sentiment_confidence",
            "sentiment_scores",
            "urgency_score",
            "urgency_queue",
            "base_urgency_score",
            "hazard_boost",
            "hazard_terms",
        }
        self.assertTrue(expected_keys.issubset(prediction))
        self.assertEqual(prediction["raw_text"], text)
        self.assertEqual(prediction["clean_text"], clean_text(text))
        self.assertEqual(prediction["predicted_department"], "Electricity")
        self.assertIn(prediction["urgency_queue"], {"low", "medium", "high", "immediate"})
        self.assertIsInstance(prediction["department_scores"], list)
        self.assertIsInstance(prediction["sentiment_scores"], list)
        self.assertGreaterEqual(prediction["urgency_score"], 0)
        self.assertLessEqual(prediction["urgency_score"], 100)
        self.assertIn("fire", prediction["hazard_terms"])

    def test_predict_complaint_rejects_empty_text(self) -> None:
        for text in ["", "   ", "\n\t"]:
            with self.subTest(text=repr(text)):
                with self.assertRaisesRegex(ValueError, "cannot be empty"):
                    predict_complaint(text)

    def test_validate_complaint_text_rejects_non_string_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a string"):
            validate_complaint_text(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
