"""Check the alert speaker on the Jetson Nano (or the PC).

    python3 -m hw.check_speaker                 # list devices and play a test beep
    python3 -m hw.check_speaker --sound camera_suspected
    python3 -m hw.check_speaker --simulate      # fake score stream -> decision -> speaker
    python3 -m hw.check_speaker --record runs/speaker-check.json

The test beep is generated here when hw/sounds/test.wav does not exist.
Nothing in this tool needs the model or the camera.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

from hw import tones
from hw.alert import AlertController
from hw.speaker import DEFAULT_SOUNDS, Speaker, environment_summary


def ensure_tone_files(sounds_dir):
    """Create chime files for any missing sound so the check can always run."""
    created = []
    for name in tones.PATTERNS:
        path = Path(sounds_dir) / (name + ".wav")
        if not path.is_file():
            tones.write_pattern(path, name)
            created.append(name)
    return created


def simulated_scores():
    """A person in ordinary glasses, nobody, then a person in camera glasses."""
    ordinary = [0.1, 0.2, 0.15, 0.3, 0.05, 0.2, 0.1, 0.25]
    nobody = [None] * 4
    camera = [0.9, 0.8, 0.4, 0.95, 0.85, 0.9, 0.7, 0.88, 0.93, 0.91, 0.9, 0.92]
    return ordinary + nobody + camera


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "speaker.example.json"))
    parser.add_argument("--backend", help="aplay, winsound, null or auto")
    parser.add_argument("--device", help="ALSA device, e.g. plughw:CARD=Device,DEV=0")
    parser.add_argument("--sound", default="test", help="file name in hw/sounds without .wav")
    parser.add_argument("--volume", type=int, help="ALSA mixer volume in percent")
    parser.add_argument("--simulate", action="store_true", help="run a fake score stream through the alert logic")
    parser.add_argument("--fps", type=float, default=10.0, help="frame rate of the simulation")
    parser.add_argument("--record", help="write the check result to this JSON file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    overrides = {key: value for key, value in (("backend", args.backend), ("device", args.device)) if value}
    environment = environment_summary()
    print("audio environment:", json.dumps(environment, ensure_ascii=False, indent=2))

    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sounds_dir = config.get("speaker", {}).get("sounds_dir", str(DEFAULT_SOUNDS))
    if not Path(sounds_dir).is_absolute():
        sounds_dir = str(config_path.resolve().parent / sounds_dir)
    created = ensure_tone_files(sounds_dir)
    if created:
        print("created chime files (no voice yet):", ", ".join(created))

    result = dict(environment=environment, created_tones=created)
    if args.simulate:
        controller = AlertController.from_config_file(config_path, model_version="simulation", **overrides)
        controller.event_log = None
        result["startup"] = controller.start()
        controller.speaker.wait()
        states = []
        for score in simulated_scores():
            decision = controller.update(dict(camera_probability=score))
            states.append(decision["state"] + (":" + decision["speaker"] if decision["alert"] else ""))
            time.sleep(1.0 / args.fps)
        controller.speaker.wait()
        controller.close()
        print("frame states:", " ".join(states))
        result.update(states=states, alerts=controller.alerts, speaker_dropped=controller.dropped)
        ok = controller.alerts >= 1 and controller.dropped == 0
    else:
        speaker = Speaker.from_config(dict(config.get("speaker", {}), sounds_dir=sounds_dir), **overrides)
        if args.volume is not None:
            result["volume_set"] = speaker.set_volume(args.volume)
        start = time.monotonic()
        status = speaker.play(args.sound, force=True)
        launch_ms = (time.monotonic() - start) * 1000
        finished = speaker.wait() if status == "started" else False
        result.update(backend=speaker.backend, device=speaker.device, sound=args.sound, status=status,
                      launch_ms=round(launch_ms, 2), finished=finished, error=speaker.last_error)
        print("play {} -> {} (launch {:.1f} ms, error={})".format(args.sound, status, launch_ms, speaker.last_error))
        ok = status == "started" and speaker.last_error is None
    result["ok"] = ok
    if args.record:
        path = Path(args.record)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("speaker check:", "OK" if ok else "FAILED (did you hear it? see hw/README.md)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
