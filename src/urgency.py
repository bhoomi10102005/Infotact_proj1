from __future__ import annotations

import re
from typing import Any, Mapping


SENTIMENT_URGENCY_WEIGHTS = {
    "Critical": 1.00,
    "Negative": 0.72,
    "Neutral": 0.42,
    "Positive": 0.12,
}
SENTIMENT_URGENCY_FLOORS = {
    "Critical": 78,
    "Negative": 52,
    "Neutral": 28,
    "Positive": 8,
}
QUEUE_THRESHOLDS = {
    "medium": 25,
    "high": 50,
    "immediate": 75,
}

MAX_HAZARD_BOOST = 30


def extract_hazard_terms(text: str) -> list[str]:
    if not isinstance(text, str):
        return []

    lowered = text.lower()
    matched_terms: list[str] = []
    for label, pattern, _ in HAZARD_PATTERNS:
        if re.search(pattern, lowered):
            matched_terms.append(label)
    return matched_terms


def calculate_hazard_boost(text: str) -> int:
    if not isinstance(text, str):
        return 0

    lowered = text.lower()
    raw_boost = 0
    for _, pattern, boost in HAZARD_PATTERNS:
        if re.search(pattern, lowered):
            raw_boost += boost
    return min(raw_boost, MAX_HAZARD_BOOST)


def queue_from_score(score: int) -> str:
    if score >= QUEUE_THRESHOLDS["immediate"]:
        return "immediate"
    if score >= QUEUE_THRESHOLDS["high"]:
        return "high"
    if score >= QUEUE_THRESHOLDS["medium"]:
        return "medium"
    return "low"


def score_urgency(
    probabilities: Mapping[str, float],
    predicted_sentiment: str,
    text: str,
) -> dict[str, Any]:
    probability_map = {label: float(value) for label, value in probabilities.items()}
    base_score = 100 * sum(
        probability_map.get(label, 0.0) * weight
        for label, weight in SENTIMENT_URGENCY_WEIGHTS.items()
    )
    base_score = max(base_score, float(SENTIMENT_URGENCY_FLOORS.get(predicted_sentiment, 0)))
    hazard_boost = calculate_hazard_boost(text)
    urgency_score = int(round(min(100.0, base_score + hazard_boost)))
    urgency_queue = queue_from_score(urgency_score)

    return {
        "urgency_score": urgency_score,
        "urgency_queue": urgency_queue,
        "base_urgency_score": round(float(base_score), 4),
        "hazard_boost": int(hazard_boost),
        "hazard_terms": extract_hazard_terms(text),
    }
