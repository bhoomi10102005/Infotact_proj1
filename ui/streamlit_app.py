from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import predict_complaint  # noqa: E402


APP_TITLE = "Citizen Grievance Routing"
DEFAULT_COMPLAINT = "There is no water supply in our colony since morning and residents need immediate help."
EXAMPLE_COMPLAINTS = {
    "Water": "There is no water supply in our colony since morning and residents need immediate help.",
    "Sanitation": "Garbage has not been collected near the market for 3 days and the smell is becoming unbearable.",
    "Roads": "The main road has deep potholes near the school and vehicles are slipping during peak hours.",
    "Transport": "Bus service is unavailable after 10 PM in our area and commuters are stranded every night.",
    "Emergency": (
        "Power outage and electric wires are sparking near the junction. "
        "Residents report fire risk and need emergency repair."
    ),
}
QUEUE_STYLES = {
    "low": {"label": "Low", "color": "#2f855a", "background": "#e6ffed"},
    "medium": {"label": "Medium", "color": "#975a16", "background": "#fff7df"},
    "high": {"label": "High", "color": "#c05621", "background": "#fff0e6"},
    "immediate": {"label": "Immediate", "color": "#c53030", "background": "#ffe5e5"},
}


def _initialize_state() -> None:
    st.session_state.setdefault("complaint_text", DEFAULT_COMPLAINT)


def _set_example(text: str) -> None:
    st.session_state["complaint_text"] = text


def _format_confidence(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _scores_frame(scores: list[dict[str, Any]], label_key: str) -> pd.DataFrame:
    if not scores:
        return pd.DataFrame(columns=[label_key.title(), "Confidence"])

    frame = pd.DataFrame(scores)
    frame["confidence"] = (frame["confidence"] * 100).round(2)
    return frame.rename(columns={label_key: label_key.title(), "confidence": "Confidence"})


def _render_queue_badge(queue: str) -> None:
    style = QUEUE_STYLES.get(queue, QUEUE_STYLES["medium"])
    st.markdown(
        f"""
        <div style="
            border-left: 6px solid {style['color']};
            background: {style['background']};
            color: {style['color']};
            padding: 0.8rem 1rem;
            border-radius: 0.35rem;
            font-weight: 700;
            margin-top: 0.25rem;
        ">
            {style['label']} urgency queue
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_score_chart(frame: pd.DataFrame, label_column: str) -> None:
    if frame.empty:
        st.info("Confidence scores are not available for this model.")
        return

    chart_frame = frame.set_index(label_column)
    st.bar_chart(chart_frame["Confidence"], height=220)
    st.dataframe(frame, hide_index=True, use_container_width=True)


def render_prediction(prediction: dict[str, Any]) -> None:
    st.subheader("Prediction")
    metrics = st.columns(4)
    metrics[0].metric("Department", prediction["predicted_department"])
    metrics[1].metric("Department confidence", _format_confidence(prediction["department_confidence"]))
    metrics[2].metric("Sentiment", prediction["predicted_sentiment"])
    metrics[3].metric("Sentiment confidence", _format_confidence(prediction["sentiment_confidence"]))

    urgency_left, urgency_right = st.columns([1, 3])
    with urgency_left:
        st.metric("Urgency score", f"{prediction['urgency_score']}/100")
    with urgency_right:
        _render_queue_badge(prediction["urgency_queue"])

    if prediction["hazard_terms"]:
        st.warning("Hazard terms matched: " + ", ".join(prediction["hazard_terms"]))
    else:
        st.caption("No explicit hazard terms matched.")

    with st.expander("Cleaned text", expanded=False):
        st.write(prediction["clean_text"])

    department_frame = _scores_frame(prediction["department_scores"], "department")
    sentiment_frame = _scores_frame(prediction["sentiment_scores"], "sentiment")

    left, right = st.columns(2)
    with left:
        st.subheader("Department scores")
        _render_score_chart(department_frame, "Department")
    with right:
        st.subheader("Sentiment scores")
        _render_score_chart(sentiment_frame, "Sentiment")


def render_app() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":clipboard:", layout="wide")
    _initialize_state()

    st.title(APP_TITLE)
    st.caption("Local demo using the saved Week 2 and Week 3 models.")

    api_url = os.getenv("API_URL")
    if api_url:
        st.info(f"API_URL is set to `{api_url}`. This demo currently uses local model inference.")

    st.subheader("Try an example")
    example_columns = st.columns(len(EXAMPLE_COMPLAINTS))
    for column, (label, text) in zip(example_columns, EXAMPLE_COMPLAINTS.items()):
        column.button(label, use_container_width=True, on_click=_set_example, args=(text,))

    complaint_text = st.text_area(
        "Complaint text",
        key="complaint_text",
        height=170,
        placeholder="Describe the citizen complaint here...",
    )

    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

    if not predict_clicked:
        return

    if not complaint_text.strip():
        st.warning("Please enter a complaint before running prediction.")
        return

    try:
        with st.spinner("Scoring complaint..."):
            prediction = predict_complaint(complaint_text)
        render_prediction(prediction)
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to score this complaint: {exc}")


if __name__ == "__main__":
    render_app()
