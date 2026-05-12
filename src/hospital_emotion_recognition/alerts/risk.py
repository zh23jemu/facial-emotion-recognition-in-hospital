from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class EmotionRisk:
    risk_level: str
    intensity: int
    should_alert: bool
    reason: str


def estimate_intensity(confidence: float, emotion: str, previous_confidence: float | None = None) -> int:
    base = int(round(max(0.0, min(confidence, 1.0)) * 100))
    if previous_confidence is None:
        return base
    trend_bonus = max(0, int(round((confidence - previous_confidence) * 30)))
    return min(100, base + trend_bonus)


def judge_risk(
    hospital_emotion: str,
    intensity: int,
    medium_threshold: int = 60,
    high_threshold: int = 80,
    warning_emotions: list[str] | None = None,
) -> EmotionRisk:
    warnings = set(warning_emotions or ["Anger", "Irritability", "Anxiety"])
    if hospital_emotion not in warnings:
        return EmotionRisk("low", intensity, False, "non-warning emotion")
    if intensity >= high_threshold:
        return EmotionRisk("high", intensity, True, f"{hospital_emotion} intensity >= {high_threshold}")
    if intensity >= medium_threshold:
        return EmotionRisk("medium", intensity, True, f"{hospital_emotion} intensity >= {medium_threshold}")
    return EmotionRisk("low", intensity, False, "below medium threshold")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")
