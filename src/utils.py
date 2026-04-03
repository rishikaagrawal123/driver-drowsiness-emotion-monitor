from __future__ import annotations
import math
from typing import Iterable, Tuple


def euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.dist(p1, p2)



def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))



def normalize(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return clamp((value - low) / (high - low), 0.0, 1.0)



def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
