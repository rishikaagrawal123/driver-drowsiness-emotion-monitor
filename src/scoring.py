from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
from .config import Config
from .utils import clamp


@dataclass
class ScoreState:
    fatigue_score: float = 0.0


class RiskScorer:
    def __init__(self):
        self.cfg = Config()
        self.state = ScoreState()

    def update(self, drowsy_metrics: Dict, emotion_metrics: Dict) -> Dict[str, object]:
        drowsy_part = drowsy_metrics.get("drowsiness_component", 0.0)
        yawn_part = drowsy_metrics.get("yawn_component", 0.0)
        distraction_part = drowsy_metrics.get("distraction_component", 0.0)
        emotion_part = emotion_metrics.get("negative_score", 0.0)

        instant_risk = (
            self.cfg.W_DROWSY * drowsy_part
            + self.cfg.W_YAWN * yawn_part
            + self.cfg.W_DISTRACTION * distraction_part
            + self.cfg.W_EMOTION * emotion_part
        ) * 100.0

        smoothed = (
            self.cfg.SCORE_SMOOTHING * self.state.fatigue_score
            + (1 - self.cfg.SCORE_SMOOTHING) * instant_risk
        )
        self.state.fatigue_score = clamp(smoothed, 0.0, 100.0)

        if self.state.fatigue_score >= self.cfg.CRITICAL_THRESHOLD:
            level = "CRITICAL"
        elif self.state.fatigue_score >= self.cfg.HIGH_THRESHOLD:
            level = "HIGH"
        elif self.state.fatigue_score >= self.cfg.CAUTION_THRESHOLD:
            level = "CAUTION"
        else:
            level = "SAFE"

        return {
            "instant_risk": round(instant_risk, 2),
            "fatigue_score": round(self.state.fatigue_score, 2),
            "alert_level": level,
        }
