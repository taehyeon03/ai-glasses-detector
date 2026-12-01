"""State transitions for one eyewear observation at a time."""

from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class WarningEvent:
    state: str
    seconds: float


class TwoStageWarning:
    """Require two positive scores in each of two separate frame windows."""

    def __init__(self, threshold=0.5):
        if not isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        self.threshold = threshold
        self.recent = deque(maxlen=4)
        self.confirmation = []
        self.state = "clear"
        self.last_seconds = None

    def update(self, score, seconds):
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Frame time must be finite and non-negative.")
        if self.last_seconds is not None and seconds <= self.last_seconds:
            raise ValueError("Frame times must be strictly increasing.")
        if score is not None and (not isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Score must be between 0 and 1, or None.")
        self.last_seconds = seconds
        if self.state == "warning":
            return None

        positive = score is not None and score >= self.threshold
        if self.state == "suspected":
            self.confirmation.append(positive)
            if sum(self.confirmation) >= 2:
                self.state = "warning"
                return WarningEvent(self.state, seconds)
            if len(self.confirmation) == 4:
                self.state = "clear"
                self.recent.clear()
                return WarningEvent(self.state, seconds)
            return None

        self.recent.append(positive)
        if sum(self.recent) >= 2:
            self.state = "suspected"
            self.confirmation.clear()
            return WarningEvent(self.state, seconds)
        return None
