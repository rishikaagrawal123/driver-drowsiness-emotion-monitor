from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
from .config import Config
from .utils import euclidean, normalize


@dataclass
class DrowsinessState:
    blink_count: int = 0
    yawn_count: int = 0
    closed_eye_frames: int = 0
    yawn_frames: int = 0
    drowsy_flag: bool = False
    distracted_flag: bool = False


class DrowsinessAnalyzer:
    def __init__(self):
        self.cfg = Config()
        self.state = DrowsinessState()

    def _ear_for_eye(self, points: List[Tuple[int, int]], idxs: Tuple[int, int, int, int, int, int]) -> float:
        p1, p2, p3, p4, p5, p6 = [points[i] for i in idxs]
        vertical = euclidean(p2, p6) + euclidean(p3, p5)
        horizontal = 2.0 * euclidean(p1, p4)
        if horizontal == 0:
            return 0.0
        return vertical / horizontal

    def _mar(self, points: List[Tuple[int, int]]) -> float:
        left = points[self.cfg.MOUTH_LEFT]
        right = points[self.cfg.MOUTH_RIGHT]
        top = points[self.cfg.UPPER_LIP]
        bottom = points[self.cfg.LOWER_LIP]
        horizontal = euclidean(left, right)
        vertical = euclidean(top, bottom)
        if horizontal == 0:
            return 0.0
        return vertical / horizontal

    def _distraction_score(self, points: List[Tuple[int, int]]) -> float:
        nose = points[self.cfg.NOSE_TIP]
        left = points[self.cfg.LEFT_FACE_EDGE]
        right = points[self.cfg.RIGHT_FACE_EDGE]
        total = euclidean(left, right)
        if total == 0:
            return 0.0
        nose_left_ratio = euclidean(left, nose) / total
        # near 0.5 is front facing; farther means turned away
        return abs(nose_left_ratio - 0.5) * 2.0

    def update(self, points: List[Tuple[int, int]]) -> Dict[str, float | bool | int]:
        left_ear = self._ear_for_eye(points, self.cfg.LEFT_EYE)
        right_ear = self._ear_for_eye(points, self.cfg.RIGHT_EYE)
        ear = (left_ear + right_ear) / 2.0
        mar = self._mar(points)
        distraction_score = self._distraction_score(points)
        distracted = distraction_score > self.cfg.DISTRACTION_THRESHOLD

        if ear < self.cfg.EAR_THRESHOLD:
            self.state.closed_eye_frames += 1
        else:
            if self.state.closed_eye_frames >= 2:
                self.state.blink_count += 1
            self.state.closed_eye_frames = 0

        self.state.drowsy_flag = self.state.closed_eye_frames >= self.cfg.EAR_CONSEC_FRAMES

        if mar > self.cfg.YAWN_THRESHOLD:
            self.state.yawn_frames += 1
        else:
            if self.state.yawn_frames >= self.cfg.YAWN_CONSEC_FRAMES:
                self.state.yawn_count += 1
            self.state.yawn_frames = 0

        self.state.distracted_flag = distracted

        return {
            "ear": float(ear),
            "mar": float(mar),
            "blink_count": self.state.blink_count,
            "yawn_count": self.state.yawn_count,
            "drowsy": self.state.drowsy_flag,
            "distracted": self.state.distracted_flag,
            "drowsiness_component": normalize(self.cfg.EAR_THRESHOLD - ear, 0.0, 0.12)
            if ear < self.cfg.EAR_THRESHOLD else 0.0,
            "yawn_component": normalize(mar, self.cfg.YAWN_THRESHOLD, self.cfg.YAWN_THRESHOLD + 0.35),
            "distraction_component": normalize(distraction_score, self.cfg.DISTRACTION_THRESHOLD, 0.9),
            "distraction_score": float(distraction_score),
            "closed_eye_frames": self.state.closed_eye_frames,
            "yawn_frames": self.state.yawn_frames,
        }
