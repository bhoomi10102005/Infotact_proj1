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
HAZARD_PATTERNS: tuple[tuple[str, str, int], ...] = (
    ("life_or_death", r"\blife[\s-]+or[\s-]+death\b", 25),
    ("fire", r"\bfire\b", 20),
    ("blast", r"\bblast(?:ed)?\b", 18),
    ("electric_shock", r"\belectric(?:al)? shock\b|\belectrocution\b|\bshock\b", 18),
    ("collapsed", r"\bcollaps(?:e|ed|ing)\b", 18),
    ("accident", r"\baccident\b|\bcrash\b", 16),
    ("ambulance", r"\bambulance\b", 16),
    ("emergency", r"\bemergency\b", 15),
    ("flood", r"\bflood(?:ing)?\b", 14),
    ("unsafe", r"\bunsafe\b|\bdanger(?:ous)?\b|\bhazard\b", 14),
    ("sparking", r"\bspark(?:ing|s)?\b|\bshort circuit\b", 12),
    ("urgent", r"\burgent(?:ly)?\b|\bimmediately\b", 10),
    ("dengue", r"\bdengue\b|\bmosquito(?:es)? breeding\b", 10),
)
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
