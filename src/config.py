from dataclasses import dataclass


@dataclass
class Config:
    # Eye landmark indices from MediaPipe Face Mesh
    LEFT_EYE = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE = (362, 385, 387, 263, 373, 380)

    # Mouth landmarks for a simple MAR approximation
    MOUTH_LEFT = 78
    MOUTH_RIGHT = 308
    UPPER_LIP = 13
    LOWER_LIP = 14

    # Distraction / head-orientation related landmarks
    NOSE_TIP = 1
    LEFT_FACE_EDGE = 234
    RIGHT_FACE_EDGE = 454

    EAR_THRESHOLD = 0.22
    EAR_CONSEC_FRAMES = 15
    YAWN_THRESHOLD = 0.55
    YAWN_CONSEC_FRAMES = 12
    DISTRACTION_THRESHOLD = 0.38

    # Weighted risk scoring
    W_DROWSY = 0.45
    W_YAWN = 0.20
    W_DISTRACTION = 0.20
    W_EMOTION = 0.15

    # Exponential smoothing
    SCORE_SMOOTHING = 0.85

    # Alarm thresholds (0-100)
    CAUTION_THRESHOLD = 35
    HIGH_THRESHOLD = 60
    CRITICAL_THRESHOLD = 80

    # Emotion labels must match training order
    EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    NEGATIVE_EMOTIONS = {"angry", "fear", "sad", "disgust"}
