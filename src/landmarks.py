from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import cv2
import mediapipe as mp


class FaceLandmarkDetector:
    def __init__(self, max_num_faces: int = 1):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame_bgr) -> Tuple[Optional[List[Tuple[int, int]]], Optional[Tuple[int, int, int, int]]]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None, None

        face_landmarks = results.multi_face_landmarks[0]
        points = []
        xs, ys = [], []
        for lm in face_landmarks.landmark:
            x = int(lm.x * w)
            y = int(lm.y * h)
            points.append((x, y))
            xs.append(x)
            ys.append(y)

        x_min, x_max = max(min(xs) - 20, 0), min(max(xs) + 20, w)
        y_min, y_max = max(min(ys) - 20, 0), min(max(ys) + 20, h)
        bbox = (x_min, y_min, x_max, y_max)
        return points, bbox
