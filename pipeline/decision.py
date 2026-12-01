"""Turn per-frame camera-glasses scores into a debounced alert decision.

This module has no hardware dependency.
It runs on Python 3.6 (JetPack 4.6) and on the PC.
The input is the dictionary that `pipeline.onnx_runtime.Runtime.predict` returns.
"""
import time
from collections import deque


class FrameVote:
    """Raise an alert when `required` of the last `window` usable frames look like camera glasses.

    - A frame votes "camera" when camera_probability >= threshold.
    - A frame whose confidence max(p, 1-p) is below min_confidence does not vote.
    - Frames without a score (no face, several faces) count as missing.
      After `reset_after_missing` missing frames in a row the window is cleared,
      so that two different people are never merged into one decision.
    - After an alert, the next alert waits at least `cooldown_s` seconds.
    """

    def __init__(self, window=10, required=7, threshold=0.5, min_confidence=0.6,
                 reset_after_missing=3, cooldown_s=5.0, clock=time.monotonic):
        if not 1 <= required <= window:
            raise ValueError("required must be between 1 and window")
        if not 0.5 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0.5 and 1.0")
        self.window = window
        self.required = required
        self.threshold = threshold
        self.min_confidence = min_confidence
        self.reset_after_missing = reset_after_missing
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.votes = deque(maxlen=window)
        self.missing = 0
        self.last_alert = None

    @classmethod
    def from_config(cls, config, **overrides):
        keys = ("window", "required", "threshold", "min_confidence",
                "reset_after_missing", "cooldown_s")
        values = {key: config[key] for key in keys if key in config}
        values.update(overrides)
        return cls(**values)

    def reset(self):
        self.votes.clear()
        self.missing = 0

    def update(self, prediction):
        """Feed one frame result. Return a small dict that describes the decision."""
        now = self.clock()
        probability = prediction.get("camera_probability")
        if probability is None:
            self.missing += 1
            if self.missing >= self.reset_after_missing and self.votes:
                self.reset()
                return self._result("reset", now, probability)
            return self._result("no_score", now, probability)
        self.missing = 0
        confidence = max(probability, 1.0 - probability)
        if confidence < self.min_confidence:
            return self._result("low_confidence", now, probability)
        self.votes.append(probability >= self.threshold)
        if sum(self.votes) < self.required:
            return self._result("watching", now, probability)
        if self.last_alert is not None and now - self.last_alert < self.cooldown_s:
            return self._result("cooldown", now, probability)
        self.last_alert = now
        return self._result("alert", now, probability)

    def _result(self, state, now, probability):
        return dict(alert=state == "alert", state=state, camera_votes=sum(self.votes),
                    frames=len(self.votes), window=self.window, required=self.required,
                    camera_probability=probability, time=now)
