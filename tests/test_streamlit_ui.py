from __future__ import annotations

import unittest

import pandas as pd

from src.inference import predict_complaint
import ui.streamlit_app as streamlit_app


class TestStreamlitUISmoke(unittest.TestCase):
    def test_streamlit_app_imports_and_exposes_entrypoint(self) -> None:
        self.assertEqual(streamlit_app.APP_TITLE, "Citizen Grievance Routing")
        self.assertTrue(callable(streamlit_app.render_app))
        self.assertTrue(callable(streamlit_app.render_prediction))

    def test_streamlit_app_has_demo_examples(self) -> None:
        self.assertGreaterEqual(len(streamlit_app.EXAMPLE_COMPLAINTS), 3)
        self.assertLessEqual(len(streamlit_app.EXAMPLE_COMPLAINTS), 5)
        self.assertIn("Electricity", streamlit_app.EXAMPLE_COMPLAINTS)
        self.assertNotIn("Emergency", streamlit_app.EXAMPLE_COMPLAINTS)
        for label, complaint in streamlit_app.EXAMPLE_COMPLAINTS.items():
            with self.subTest(label=label):
                self.assertIsInstance(complaint, str)
                self.assertGreater(len(complaint.strip()), 20)

    def test_electricity_example_predicts_electricity_department(self) -> None:
        prediction = predict_complaint(streamlit_app.EXAMPLE_COMPLAINTS["Electricity"])
        self.assertEqual(prediction["predicted_department"], "Electricity")

    def test_queue_styles_cover_high_priority_queues(self) -> None:
        self.assertIn("high", streamlit_app.QUEUE_STYLES)
        self.assertIn("immediate", streamlit_app.QUEUE_STYLES)
        self.assertIn("color", streamlit_app.QUEUE_STYLES["high"])
        self.assertIn("background", streamlit_app.QUEUE_STYLES["immediate"])

    def test_scores_frame_formats_confidences_for_display(self) -> None:
        frame = streamlit_app._scores_frame(  # noqa: SLF001
            [
                {"department": "Water", "confidence": 0.81234},
                {"department": "Roads", "confidence": 0.18766},
            ],
            "department",
        )

        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(frame.columns.tolist(), ["Department", "Confidence"])
        self.assertEqual(frame["Confidence"].tolist(), [81.23, 18.77])


if __name__ == "__main__":
    unittest.main()
