"""Turn per-frame camera-glasses scores into a debounced alert decision.

This module has no hardware dependency.
It runs on Python 3.6 (JetPack 4.6) and on the PC.
The input is the dictionary that `pipeline.onnx_runtime.Runtime.predict` returns.
"""
import math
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
                 reset_after_missing=3, cooldown_s=5.0, once_per_target=False, clock=time.monotonic):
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
        self.once_per_target = once_per_target
        self.alerted = False

    @classmethod
    def from_config(cls, config, **overrides):
        keys = ("window", "required", "threshold", "min_confidence",
                "reset_after_missing", "cooldown_s", "once_per_target")
        values = {key: config[key] for key in keys if key in config}
        values.update(overrides)
        return cls(**values)

    def reset(self):
        self.votes.clear()
        self.missing = 0
        self.alerted = False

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
        if self.once_per_target and self.alerted:
            return self._result("alerted", now, probability)
        if not self.once_per_target and self.last_alert is not None and now - self.last_alert < self.cooldown_s:
            return self._result("cooldown", now, probability)
        self.last_alert = now
        self.alerted = True
        return self._result("alert", now, probability)

    def _result(self, state, now, probability):
        return dict(alert=state == "alert", state=state, camera_votes=sum(self.votes),
                    frames=len(self.votes), window=self.window, required=self.required,
                    camera_probability=probability, time=now)


class TemporalEMA:
    """Causal EMA over one inspection target.

    Ported without changes in behaviour from `camera_glasses/evaluation/temporal_decision.py`
    on the experiments/ema-decisions branch, so that the Nano uses the same rule as the
    video evaluations (5 frames per second, 2 seconds, alpha 0.3, threshold 0.5).
    """

    def __init__(self, threshold=.5, alpha=.3, fps=5., window_seconds=2., required_frames=10, max_gap=.6):
        if not 0 < alpha <= 1 or not 0 <= threshold <= 1 or fps <= 0 or window_seconds <= 0 \
                or required_frames < 1 or max_gap <= 0:
            raise ValueError("Invalid temporal decision settings")
        self.threshold = threshold
        self.alpha = alpha
        self.fps = fps
        self.window_seconds = window_seconds
        self.required_frames = required_frames
        self.max_gap = max_gap
        self.frames = deque()
        self.last_time = None
        self.last_box = None

    def reset(self):
        self.frames.clear()
        self.last_time = None
        self.last_box = None

    @staticmethod
    def overlap(a, b):
        area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
        return area / union if union > 0 else 0.

    def update(self, score, timestamp, box=None):
        if not math.isfinite(timestamp):
            raise ValueError("Invalid timestamp")
        if self.last_time is not None and timestamp <= self.last_time:
            raise ValueError("Frame timestamps must increase")
        if score is None:
            self.reset()
            return dict(ema_score=None, n_frames=0, state="abstain", reset_reason="missing_prediction")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid score")
        reason = None
        if self.last_time is not None and timestamp - self.last_time > self.max_gap:
            reason = "capture_gap"
        if box is not None and self.last_box is not None and self.overlap(box, self.last_box) < .2:
            reason = "large_box_change"
        if reason:
            self.reset()
        self.frames.append((timestamp, float(score)))
        while self.frames and (timestamp - self.frames[0][0] >= self.window_seconds
                               or len(self.frames) > self.required_frames):
            self.frames.popleft()
        value = self.frames[0][1]
        for _, p in list(self.frames)[1:]:
            value = self.alpha * p + (1 - self.alpha) * value
        self.last_time = timestamp
        self.last_box = box
        ready = len(self.frames) >= self.required_frames
        state = ("camera_glasses" if value >= self.threshold else "ordinary_glasses") if ready else "collecting"
        return dict(ema_score=value, n_frames=len(self.frames), state=state, reset_reason=reason)


class TemporalVote:
    """Causal majority vote over one inspection target, with the same `update` interface as TemporalEMA.

    The state is camera_glasses when at least `required` of the last `window` scored frames have
    score >= threshold, and ordinary_glasses otherwise, once `window` scored frames exist.
    A frame without a score (no face) is skipped instead of clearing the window, so one missed
    detection does not throw away two seconds of evidence. `reset_after_missing` missed frames in a
    row, a gap between frames longer than `max_gap`, or a jump of the glasses box clear the window,
    so that two different people are never merged into one decision.

    Chosen on 2026-12-03 from the 11 team validation clips (3 s each, 5 fps): 7 of 10 gave no false
    alarm for DINOv2, DETR and MobileNet, and no miss for DINOv2 and DETR. Four camera clips only.
    """

    def __init__(self, threshold=.5, window=10, required=7, reset_after_missing=3, max_gap=.6):
        if not 0 <= threshold <= 1 or window < 1 or not 1 <= required <= window \
                or reset_after_missing < 1 or max_gap <= 0:
            raise ValueError("Invalid temporal vote settings")
        self.threshold = threshold
        self.window = window
        self.required = required
        self.reset_after_missing = reset_after_missing
        self.max_gap = max_gap
        self.votes = deque(maxlen=window)
        self.missing = 0
        self.last_time = None
        self.last_box = None

    def reset(self):
        self.votes.clear()
        self.missing = 0
        self.last_time = None
        self.last_box = None

    overlap = staticmethod(TemporalEMA.overlap)

    def _result(self, reason):
        n = len(self.votes)
        count = sum(self.votes)
        if n < self.window:
            state = "collecting"
        else:
            state = "camera_glasses" if count >= self.required else "ordinary_glasses"
        return dict(ema_score=None, camera_votes=count, n_frames=n, required=self.required,
                    window=self.window, state=state, reset_reason=reason)

    def update(self, score, timestamp, box=None):
        if not math.isfinite(timestamp):
            raise ValueError("Invalid timestamp")
        if self.last_time is not None and timestamp <= self.last_time:
            raise ValueError("Frame timestamps must increase")
        reason = None
        if self.last_time is not None and timestamp - self.last_time > self.max_gap:
            reason = "capture_gap"
            self.reset()
        self.last_time = timestamp
        if score is None:
            self.missing += 1
            if self.missing >= self.reset_after_missing:
                last_time = self.last_time
                self.reset()
                self.last_time = last_time
                return self._result("missing_prediction")
            return self._result(reason)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid score")
        self.missing = 0
        if box is not None and self.last_box is not None and self.overlap(box, self.last_box) < .2:
            last_time = self.last_time
            self.reset()
            self.last_time = last_time
            reason = "large_box_change"
        self.votes.append(score >= self.threshold)
        if box is not None:
            self.last_box = box
        return self._result(reason)


class EmaDecision:
    """Alert wrapper around TemporalEMA with the same `update(prediction)` interface as FrameVote."""

    def __init__(self, threshold=.5, alpha=.3, fps=5., window_seconds=2., required_frames=10, max_gap=.6,
                 cooldown_s=5.0, once_per_target=False, clock=time.monotonic):
        self.once_per_target = once_per_target
        self.alerted = False
        self.ema = TemporalEMA(threshold, alpha, fps, window_seconds, required_frames, max_gap)
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.last_alert = None
        self.window = required_frames
        self.required = required_frames

    @classmethod
    def from_config(cls, config, **overrides):
        keys = ("threshold", "alpha", "fps", "window_seconds", "required_frames", "max_gap", "cooldown_s",
                "once_per_target")
        values = {key: config[key] for key in keys if key in config}
        values.update(overrides)
        return cls(**values)

    def update(self, prediction):
        timestamp = prediction.get("frame_received_at")
        if timestamp is None:
            timestamp = self.clock()
        result = self.ema.update(prediction.get("camera_probability"), timestamp,
                                 prediction.get("estimated_glasses_box"))
        state = result["state"]
        if result["reset_reason"] is not None:
            # A new person (face lost, capture gap or a jump of the glasses box) may alert again.
            self.alerted = False
        if result["reset_reason"] == "missing_prediction":
            state = "reset"
        elif result["state"] == "camera_glasses":
            now = self.clock()
            if self.once_per_target and self.alerted:
                state = "alerted"
            elif not self.once_per_target and self.last_alert is not None \
                    and now - self.last_alert < self.cooldown_s:
                state = "cooldown"
            else:
                self.last_alert = now
                self.alerted = True
                state = "alert"
        return dict(alert=state == "alert", state=state, ema_score=result["ema_score"],
                    frames=result["n_frames"], camera_votes=result["n_frames"] if state == "alert" else 0,
                    reset_reason=result["reset_reason"], camera_probability=prediction.get("camera_probability"),
                    time=timestamp)


def make_decision(config):
    """Build the decision rule named by config["mode"]: "ema" (default) or "vote"."""
    config = dict(config or {})
    mode = config.pop("mode", "ema")
    if mode == "ema":
        return EmaDecision.from_config(config)
    if mode == "vote":
        return FrameVote.from_config(config)
    raise ValueError("unknown decision mode {}".format(mode))
