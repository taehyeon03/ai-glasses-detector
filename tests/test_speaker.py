import json
import tempfile
import unittest
from pathlib import Path

from hw import tones
from hw.alert import AlertController
from hw.speaker import Speaker, wav_duration


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class SpeakerTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.sounds = Path(self.dir.name)
        for name in tones.PATTERNS:
            tones.write_pattern(self.sounds / (name + ".wav"), name)
        self.clock = Clock()
        self.speaker = Speaker(self.sounds, backend="null", cooldown_s=5.0, clock=self.clock)

    def tearDown(self):
        self.dir.cleanup()

    def test_tone_files_are_valid_wav(self):
        self.assertAlmostEqual(wav_duration(self.sounds / "test.wav"), 0.5, places=2)

    def test_busy_requests_are_dropped_not_queued(self):
        self.assertEqual(self.speaker.play("camera_suspected"), "started")
        self.assertEqual(self.speaker.play("startup"), "busy")
        self.clock.now += 10
        self.assertEqual(self.speaker.play("startup"), "started")

    def test_same_sound_respects_cooldown(self):
        self.assertEqual(self.speaker.play("test"), "started")
        self.clock.now += 1
        self.assertEqual(self.speaker.play("test"), "cooldown")
        self.assertEqual(self.speaker.play("test", force=True), "started")

    def test_missing_and_muted(self):
        self.assertEqual(self.speaker.play("nothing"), "missing")
        self.speaker.muted = True
        self.assertEqual(self.speaker.play("test"), "muted")


class AlertControllerTests(unittest.TestCase):
    def test_alert_plays_sound_and_logs_without_images(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in tones.PATTERNS:
                tones.write_pattern(folder / "sounds" / (name + ".wav"), name)
            config = dict(speaker=dict(backend="null", sounds_dir="sounds"),
                          decision=dict(mode="vote", window=3, required=3), event_log=str(folder / "events.jsonl"))
            (folder / "config.json").write_text(json.dumps(config))
            controller = AlertController.from_config_file(folder / "config.json", model_version="m1")
            self.assertEqual(controller.start(), "started")
            controller.speaker.stop()
            results = [controller.update(dict(camera_probability=0.9)) for _ in range(3)]
            self.assertTrue(results[-1]["alert"])
            self.assertEqual(results[-1]["speaker"], "started")
            controller.close()
            events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
            self.assertEqual([e["event"] for e in events], ["startup", "alert", "stop"])
            self.assertEqual(events[1]["model_version"], "m1")
            self.assertFalse(any("image" in key or "frame" == key for e in events for key in e))


if __name__ == "__main__":
    unittest.main()
