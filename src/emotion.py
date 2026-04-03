from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from .config import Config


class EmotionAnalyzer:
    def __init__(self, model_path: str = "model/emotion_model.h5"):
        self.cfg = Config()
        self.model_path = Path(model_path)
        self.model = None
        self.labels = self.cfg.EMOTION_LABELS
        self._load_model_if_available()

    def _load_model_if_available(self):
        if not self.model_path.exists():
            return
        try:
            from tensorflow.keras.models import load_model
            self.model = load_model(self.model_path)
        except Exception:
            self.model = None

    def predict(self, frame_bgr, bbox) -> Dict[str, object]:
        if bbox is None:
            return {
                "emotion": "no_face",
                "emotion_score": 0.0,
                "negative_score": 0.0,
                "probs": {label: 0.0 for label in self.labels},
            }

        x1, y1, x2, y2 = bbox
        face = frame_bgr[y1:y2, x1:x2]
        if face.size == 0:
            return {
                "emotion": "invalid_face",
                "emotion_score": 0.0,
                "negative_score": 0.0,
                "probs": {label: 0.0 for label in self.labels},
            }

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48, 48))
        arr = resized.astype("float32") / 255.0
        arr = np.expand_dims(arr, axis=(0, -1))

        if self.model is None:
            # Graceful fallback when the model has not been trained yet.
            probs = {label: 0.0 for label in self.labels}
            probs["neutral"] = 1.0
            return {
                "emotion": "neutral",
                "emotion_score": 1.0,
                "negative_score": 0.0,
                "probs": probs,
            }

        pred = self.model.predict(arr, verbose=0)[0]
        pred = pred / max(pred.sum(), 1e-8)
        probs = {label: float(score) for label, score in zip(self.labels, pred)}
        emotion = self.labels[int(np.argmax(pred))]
        emotion_score = float(np.max(pred))
        negative_score = float(sum(probs[e] for e in self.cfg.NEGATIVE_EMOTIONS))
        return {
            "emotion": emotion,
            "emotion_score": emotion_score,
            "negative_score": negative_score,
            "probs": probs,
        }
