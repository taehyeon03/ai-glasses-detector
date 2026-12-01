"""Connect the frame decision to the speaker and to the event log.

Usage inside the camera loop (one call per frame, never blocks):

    controller = AlertController.from_config_file("hw/speaker.example.json", model_version="...")
    controller.start()
    for rgb in camera:
        prediction = runtime.predict(rgb)
        controller.update(prediction)
    controller.close()

The event log stores time, decision, score and model version only.
It never stores frames or face crops (FR-08, NFR-07).
"""
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from hw.speaker import Speaker
from pipeline.decision import FrameVote

LOG = logging.getLogger("hw.alert")

ALERT_SOUND = "camera_suspected"
STARTUP_SOUND = "startup"
ERROR_SOUND = "error"


class AlertController:
    def __init__(self, vote, speaker, event_log=None, model_version=None):
        self.vote = vote
        self.speaker = speaker
        self.event_log = Path(event_log) if event_log else None
        self.model_version = model_version
        self.alerts = 0
        self.dropped = 0

    @classmethod
    def from_config(cls, config, model_version=None, **speaker_overrides):
        vote = FrameVote.from_config(config.get("decision", {}))
        speaker = Speaker.from_config(config.get("speaker", {}), **speaker_overrides)
        return cls(vote, speaker, config.get("event_log"), model_version)

    @classmethod
    def from_config_file(cls, path, model_version=None, **speaker_overrides):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        root = Path(path).resolve().parent
        speaker = config.setdefault("speaker", {})
        if "sounds_dir" in speaker and not Path(speaker["sounds_dir"]).is_absolute():
            speaker["sounds_dir"] = str(root / speaker["sounds_dir"])
        return cls.from_config(config, model_version, **speaker_overrides)

    def start(self):
        """Play the startup sound so the operator knows the speaker works."""
        status = self.speaker.play(STARTUP_SOUND, force=True)
        self._log(dict(event="startup", speaker=status))
        return status

    def update(self, prediction):
        decision = self.vote.update(prediction)
        if decision["state"] == "reset":
            self._log(dict(event="window_reset"))
        if not decision["alert"]:
            return decision
        status = self.speaker.play(ALERT_SOUND, force=True)
        self.alerts += 1
        if status != "started":
            self.dropped += 1
        decision["speaker"] = status
        self._log(dict(event="alert", label="camera_glasses_suspected",
                       camera_probability=round(prediction["camera_probability"], 4),
                       camera_votes=decision["camera_votes"], frames=decision["frames"],
                       speaker=status, speaker_error=self.speaker.last_error if status != "started" else None))
        return decision

    def device_error(self, device, message):
        """Report a camera or engine failure (FR-09). The error sound is best effort."""
        status = self.speaker.play(ERROR_SOUND)
        self._log(dict(event="device_error", device=device, message=str(message), speaker=status))

    def close(self):
        self.speaker.stop()
        self._log(dict(event="stop", alerts=self.alerts, speaker_dropped=self.dropped))

    def _log(self, record):
        record = dict(time=datetime.now(timezone.utc).isoformat(), monotonic=round(time.monotonic(), 3),
                      model_version=self.model_version, **record)
        LOG.info("%s", record)
        if self.event_log is None:
            return
        try:
            self.event_log.parent.mkdir(parents=True, exist_ok=True)
            with self.event_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as error:
            LOG.error("event log write failed: %s", error)
