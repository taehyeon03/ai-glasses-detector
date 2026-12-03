"""Run camera -> model -> decision -> speaker on the Jetson Nano and record timings.

    # model speed only (no camera)
    python3 -m hw.run_detector --bundle ~/models/BUNDLE --benchmark-only

    # CSI camera, 5 frames per second like the video evaluations, 30 minutes
    python3 -m hw.run_detector --bundle ~/models/BUNDLE --camera csi --minutes 30

    # PC test with a looped image or video
    python3 -m hw.run_detector --bundle BUNDLE --camera file:face.jpg --seconds 20 --providers cpu

Written to runs/nano-<time>/ (no images, no video):
    environment.json   board, JetPack, power mode, providers, model hash
    frames.jsonl       per-frame score, reason, decision and timings
    tegrastats.log     RAM, CPU/GPU load and temperatures once per second (on the Nano)
    summary.json       p50/p95 latencies, achieved FPS, maximum RAM and temperature
    alerts.jsonl       alert events (time, score, model hash, speaker status)
"""
import argparse
import json
import os
import platform
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2

from hw.alert import AlertController
from hw.nano_runtime import NanoRuntime, summarize

HERE = Path(__file__).resolve().parent


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def command_output(command):
    try:
        return subprocess.check_output(command, stderr=subprocess.STDOUT, universal_newlines=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def board_environment():
    return dict(time=datetime.now(timezone.utc).isoformat(), python=sys.version.split()[0],
                platform=platform.platform(), machine=platform.machine(),
                tegra_release=read_text("/etc/nv_tegra_release"),
                model=read_text("/proc/device-tree/model"),
                nvpmodel=command_output(["nvpmodel", "-q"]),
                jetson_clocks=command_output(["jetson_clocks", "--show"]) if os.geteuid() == 0 else None,
                tensorrt=command_output([sys.executable, "-c", "import tensorrt; print(tensorrt.__version__)"]),
                opencv=cv2.__version__, command=sys.argv)


class Tegrastats:
    PATTERN_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
    PATTERN_SWAP = re.compile(r"SWAP (\d+)/(\d+)MB")
    PATTERN_TEMP = re.compile(r"(\w+)@(-?[\d.]+)C")

    def __init__(self, path):
        self.path = path
        self.process = None
        if shutil.which("tegrastats"):
            self.stream = open(str(path), "w")
            self.process = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=self.stream,
                                            stderr=subprocess.STDOUT)

    def stop(self):
        if self.process is None:
            return dict(available=False)
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.stream.close()
        ram, swap, temps = [], [], {}
        for line in Path(self.path).read_text().splitlines():
            match = self.PATTERN_RAM.search(line)
            if match:
                ram.append(int(match.group(1)))
            match = self.PATTERN_SWAP.search(line)
            if match:
                swap.append(int(match.group(1)))
            for name, value in self.PATTERN_TEMP.findall(line):
                temps.setdefault(name, []).append(float(value))
        return dict(available=True, samples=len(ram), ram_used_mb_max=max(ram) if ram else None,
                    ram_used_mb_first=ram[0] if ram else None, ram_used_mb_last=ram[-1] if ram else None,
                    swap_used_mb_max=max(swap) if swap else None,
                    temperature_c_max={name: max(values) for name, values in temps.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--camera", default="csi", help="csi, usb:0 or file:PATH")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--flip", type=int, default=0, help="nvvidconv flip-method for the CSI camera")
    parser.add_argument("--wbmode", type=int, default=None,
                        help="CSI white balance (nvarguscamerasrc wbmode: 1 auto, 5 daylight, 3 fluorescent, ...)")
    parser.add_argument("--saturation", type=float, default=None, help="CSI ISP saturation 0.0-2.0 (default 1.0)")
    parser.add_argument("--color-correct", default="none", choices=["none", "grayworld"],
                        help="per-frame colour correction before the model (grayworld = grey-world white balance)")
    parser.add_argument("--rate", type=float, default=5.0, help="frames per second sent to the model")
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--minutes", type=float, default=0)
    parser.add_argument("--policy", default="letterbox", choices=["letterbox", "stretch"])
    parser.add_argument("--providers", default="trt,cuda,cpu")
    parser.add_argument("--detector", default="auto", choices=["auto", "opencv", "onnxruntime"])
    parser.add_argument("--config", default=str(HERE / "speaker.example.json"))
    parser.add_argument("--no-speaker", action="store_true")
    parser.add_argument("--speaker-device", help="ALSA device, e.g. plughw:CARD=Device,DEV=0 (default: first USB card)")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--web-port", type=int, default=0, help="serve the live web view on this port (e.g. 8765)")
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out = Path(args.out or "runs/nano-{}".format(stamp))
    out.mkdir(parents=True, exist_ok=False)
    environment = board_environment()
    print("results:", out)

    runtime = NanoRuntime(args.bundle, args.policy, tuple(args.providers.split(",")), detector=args.detector,
                          engine_cache=Path(args.bundle) / "trt-cache")
    environment["runtime"] = runtime.info
    environment["color"] = dict(wbmode=args.wbmode, saturation=args.saturation, color_correct=args.color_correct)
    print(json.dumps(runtime.info, indent=2))
    (out / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n")
    benchmark = runtime.benchmark_model()
    print("model only (ms):", benchmark)
    if args.benchmark_only:
        summary = dict(model_only_ms=benchmark, peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return 0

    from hw.camera import Camera, grayworld
    overrides = dict(backend="null") if args.no_speaker else {}
    if args.speaker_device and not args.no_speaker:
        overrides["device"] = args.speaker_device
    controller = AlertController.from_config_file(args.config, model_version=runtime.info["model_sha256"], **overrides)
    controller.event_log = out / "alerts.jsonl"
    tegra = Tegrastats(out / "tegrastats.log")
    duration = args.seconds + 60 * args.minutes
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    camera = None
    web = None
    if args.web_port:
        from hw.web import WebView
        web = WebView(args.web_port, args.web_host, sounds_dir=controller.speaker.sounds_dir).start()
        print("web view: http://<this-board>:{}/".format(args.web_port), flush=True)
    timings = {key: [] for key in ("pipeline_ms", "detector_ms", "inference_ms", "capture_to_decision_ms")}
    reasons, states = Counter(), Counter()
    processed = skipped = 0
    started = time.monotonic()
    try:
        camera = Camera(args.camera, args.width, args.height, flip=args.flip,
                        wbmode=args.wbmode, saturation=args.saturation).start()
        controller.start()
        last_count, next_due, last_report = None, time.monotonic(), time.monotonic()
        with (out / "frames.jsonl").open("w") as frames:
            while not stop["flag"] and (not duration or time.monotonic() - started < duration):
                delay = next_due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                next_due = max(next_due + 1.0 / args.rate, time.monotonic())
                bgr, captured, count = camera.latest(newer_than=last_count)
                if last_count is not None:
                    skipped += count - last_count - 1
                last_count = count
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if args.color_correct == "grayworld":
                    rgb = grayworld(rgb)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # the web view shows what the model sees
                prediction = runtime.predict(rgb)
                prediction["frame_received_at"] = captured
                decision = controller.update(prediction)
                decided = time.monotonic()
                prediction["capture_to_decision_ms"] = (decided - captured) * 1000
                processed += 1
                reasons[prediction["reason"]] += 1
                states[decision["state"]] += 1
                for key in timings:
                    if prediction.get(key) is not None:
                        timings[key].append(prediction[key])
                record = dict(t=round(decided - started, 3), frame=count, reason=prediction["reason"],
                              camera_probability=prediction.get("camera_probability"), state=decision["state"],
                              ema_score=decision.get("ema_score"),
                              **{key: round(prediction[key], 2) for key in timings if prediction.get(key) is not None})
                frames.write(json.dumps(record) + "\n")
                if web is not None:
                    web.publish(bgr, prediction, decision, controller.alerts, decision.get("speaker"),
                                fps=processed / max(decided - started, 1e-6),
                                latency_p95=summarize(timings["capture_to_decision_ms"][-50:]).get("p95"))
                if decided - last_report >= 5:
                    last_report = decided
                    print("[{:6.0f}s] fps={:.1f} p95_pipeline={}ms score={} state={} alerts={}".format(
                        decided - started, processed / (decided - started),
                        summarize(timings["pipeline_ms"][-50:]).get("p95"),
                        None if prediction.get("camera_probability") is None else round(prediction["camera_probability"], 3),
                        decision["state"], controller.alerts), flush=True)
    except Exception as error:
        controller.device_error("camera" if camera is None else "pipeline", error)
        raise
    finally:
        elapsed = time.monotonic() - started
        if camera is not None:
            camera.close()
        if web is not None:
            web.close()
        controller.close()
        system = tegra.stop()
        summary = dict(seconds=round(elapsed, 1), processed_frames=processed, skipped_camera_frames=skipped,
                       achieved_fps=round(processed / elapsed, 2) if elapsed else None, target_fps=args.rate,
                       model_only_ms=benchmark, latency_ms={key: summarize(values) for key, values in timings.items()},
                       reasons=dict(reasons), decision_states=dict(states), alerts=controller.alerts,
                       speaker_dropped=controller.dropped, system=system,
                       process_peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                       targets=dict(p95_capture_to_decision_ms=200, fps=15, ram_mb=3500, minutes=30),
                       jetson_validation="measured" if environment.get("tegra_release") else "not_a_jetson")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
