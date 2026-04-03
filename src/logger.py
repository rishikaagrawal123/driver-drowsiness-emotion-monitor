from __future__ import annotations
from pathlib import Path
from datetime import datetime
import csv


class SessionLogger:
    def __init__(self, path: str = "data/logs.csv"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "ear",
                    "mar",
                    "blink_count",
                    "yawn_count",
                    "emotion",
                    "emotion_confidence",
                    "negative_emotion_score",
                    "fatigue_score",
                    "alert_level",
                    "drowsy",
                    "distracted",
                ])

    def log(self, drowsy_metrics: dict, emotion_metrics: dict, score_metrics: dict):
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                drowsy_metrics.get("ear"),
                drowsy_metrics.get("mar"),
                drowsy_metrics.get("blink_count"),
                drowsy_metrics.get("yawn_count"),
                emotion_metrics.get("emotion"),
                emotion_metrics.get("emotion_score"),
                emotion_metrics.get("negative_score"),
                score_metrics.get("fatigue_score"),
                score_metrics.get("alert_level"),
                drowsy_metrics.get("drowsy"),
                drowsy_metrics.get("distracted"),
            ])
