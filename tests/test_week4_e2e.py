from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from api.main import app
from src.inference import predict_complaint


REALISTIC_COMPLAINTS = [
    {
        "text": "There is no water supply in our colony since morning and residents need immediate help.",
        "department": "Water",
    },
    {
        "text": "Garbage has not been collected near the market for 3 days and the smell is becoming unbearable.",
        "department": "Sanitation",
    },
    {
        "text": "The main road has deep potholes near the school and vehicles are slipping during peak hours.",
        "department": "Roads",
    },
    {
        "text": "Bus service is unavailable after 10 PM in our area and commuters are stranded every night.",
        "department": "Transport",
    },
    {
        "text": (
            "Power outage and electric wires are sparking near the junction. "
            "Residents report fire risk and need emergency repair."
        ),
        "department": "Electricity",
    },
]


class TestWeek4EndToEndSmoke(unittest.TestCase):
    def test_realistic_examples_score_through_direct_inference_and_api(self) -> None:
        with TestClient(app) as client:
            for case in REALISTIC_COMPLAINTS:
                with self.subTest(department=case["department"]):
                    direct_prediction = predict_complaint(case["text"])
                    api_response = client.post("/predict", json={"text": case["text"]})

                    self.assertEqual(api_response.status_code, 200)
                    api_prediction = api_response.json()

                    self.assertEqual(direct_prediction["predicted_department"], case["department"])
                    self.assertEqual(api_prediction["predicted_department"], case["department"])
                    self.assertEqual(api_prediction["predicted_sentiment"], direct_prediction["predicted_sentiment"])
                    self.assertEqual(api_prediction["urgency_queue"], direct_prediction["urgency_queue"])
                    self.assertGreaterEqual(api_prediction["urgency_score"], 0)
                    self.assertLessEqual(api_prediction["urgency_score"], 100)
                    self.assertTrue(api_prediction["department_scores"])
                    self.assertTrue(api_prediction["sentiment_scores"])

    def test_realistic_examples_score_through_batch_endpoint(self) -> None:
        request_payload = {
            "complaints": [{"text": case["text"]} for case in REALISTIC_COMPLAINTS],
        }

        with TestClient(app) as client:
            response = client.post("/predict/batch", json=request_payload)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["count"], len(REALISTIC_COMPLAINTS))

        for case, prediction in zip(REALISTIC_COMPLAINTS, payload["predictions"]):
            with self.subTest(department=case["department"]):
                self.assertEqual(prediction["raw_text"], case["text"])
                self.assertEqual(prediction["predicted_department"], case["department"])
                self.assertIn(prediction["urgency_queue"], {"low", "medium", "high", "immediate"})


if __name__ == "__main__":
    unittest.main()
