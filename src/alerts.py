from __future__ import annotations
import time


class AlertManager:
    def __init__(self, cooldown_seconds: float = 3.0):
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time = 0.0

    def should_alert(self, level: str) -> bool:
        if level not in {"HIGH", "CRITICAL"}:
            return False
        now = time.time()
        if now - self.last_alert_time >= self.cooldown_seconds:
            self.last_alert_time = now
            return True
        return False

    def play_alert(self):
        try:
            import winsound  # Windows only
            winsound.Beep(1600, 500)
        except Exception:
            pass
