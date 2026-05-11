from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app


class TestPredictionAPI(unittest.TestCase):
    def test_health_reports_loaded_models(self) -> None:
        with TestClient(app) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["models_loaded"])
        self.assertIsNone(payload["model_error"])

    def test_predict_returns_combined_contract(self) -> None:
        text = (
            "Power outage and electric wires are sparking near the junction. "
            "Residents report fire risk and need emergency repair."
        )

        with TestClient(app) as client:
            response = client.post("/predict", json={"text": text})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["raw_text"], text)
        self.assertEqual(payload["predicted_department"], "Electricity")
        self.assertIn("predicted_sentiment", payload)
        self.assertIn("department_confidence", payload)
        self.assertIn("sentiment_confidence", payload)
        self.assertIn("urgency_score", payload)
        self.assertIn("urgency_queue", payload)
        self.assertIn("fire", payload["hazard_terms"])
        self.assertIsInstance(payload["department_scores"], list)
        self.assertIsInstance(payload["sentiment_scores"], list)

    def test_predict_rejects_empty_text_with_400(self) -> None:
        with TestClient(app) as client:
            response = client.post("/predict", json={"text": "   "})

        self.assertEqual(response.status_code, 400)
        self.assertIn("cannot be empty", response.json()["detail"])

    def test_predict_batch_returns_ordered_predictions(self) -> None:
        payload = {
            "complaints": [
                {"text": "There is no water supply in our colony since morning."},
                {"text": "Garbage has not been collected near the market for 3 days."},
            ]
        }

        with TestClient(app) as client:
            response = client.post("/predict/batch", json=payload)

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["count"], 2)
        self.assertEqual(len(result["predictions"]), 2)
        self.assertEqual(result["predictions"][0]["predicted_department"], "Water")
        self.assertEqual(result["predictions"][1]["predicted_department"], "Sanitation")

    def test_predict_batch_rejects_empty_batch_with_400(self) -> None:
        with TestClient(app) as client:
            response = client.post("/predict/batch", json={"complaints": []})

        self.assertEqual(response.status_code, 400)
        self.assertIn("at least one complaint", response.json()["detail"])

    def test_predict_batch_identifies_empty_item_with_400(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/predict/batch",
                json={
                    "complaints": [
                        {"text": "There is no water supply in our colony since morning."},
                        {"text": ""},
                    ]
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Complaint at index 1", response.json()["detail"])
        self.assertIn("cannot be empty", response.json()["detail"])

    def test_predict_returns_500_for_model_artifact_failure(self) -> None:
        with patch("api.main.predict_complaint", side_effect=FileNotFoundError("missing model")):
            with TestClient(app) as client:
                response = client.post("/predict", json={"text": "No water supply in the colony."})

        app.state.model_error = None
        self.assertEqual(response.status_code, 500)
        self.assertIn("Model artifacts are missing or unreadable", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
