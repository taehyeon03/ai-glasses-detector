"""Evaluate fixed video windows before and after matching Nano face scale."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from camera_glasses.data.source_permissions import assert_source
from hw.nano_runtime import NanoRuntime, sha256
from hw.comparison_onnx_runtimes import ClipCropRuntime, SingleStageYoloRuntime
from hw.daepil_runtime import DaepilRuntime
from pipeline.decision import TemporalEMA, TemporalVote

CLASSES = ["ordinary_glasses", "camera_glasses"]
CONDITIONS = ["original", "nano_spatial_proxy"]
FPS = 5
FRAMES = 10


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def face_measurement(frame, detector):
    height, width = frame.shape[:2]
    scale = min(1, 640 / max(width, height))
    size = (round(width * scale), round(height * scale))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    detector.setInputSize(size)
    _, faces = detector.detect(small)
    if faces is None:
        return None
    face = max(faces, key=lambda row: row[2] * row[3])
    eyes = np.linalg.norm(face[4:6] - face[6:8])
    x, y = (face[4:6] + face[6:8]) / 2
    return [float(eyes / scale), float(x / scale), float(y / scale)]


def profile(args, detector):
    manifest = read_json(args.nano_manifest)
    assert_source({"source_sha256": manifest["fingerprint"]["listing_sha256"]})
    records = manifest["frames"]
    listing = "".join(f"{row['sha256']}  {row['name']}\n" for row in records)
    if hashlib.sha256(listing.encode()).hexdigest() != manifest["fingerprint"]["listing_sha256"]:
        raise ValueError("Nano reference manifest hash mismatch")
    sample = records[::10]
    measurements, resolutions = [], Counter()
    for row in sample:
        path = args.nano_frames / row["name"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Nano reference frame hash mismatch: {row['name']}")
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode Nano reference frame: {row['name']}")
        resolutions[frame.shape[1::-1]] += 1
        value = face_measurement(frame, detector)
        if value:
            measurements.append(value)
    if len(resolutions) != 1 or len(measurements) < len(sample) / 2:
        raise ValueError("Nano reference frames do not support a single spatial profile")
    width, height = next(iter(resolutions))
    return dict(reference=manifest["case_id"], reference_sha256=manifest["fingerprint"]["listing_sha256"],
                reference_total_frames=len(records), sampled_frames=len(sample), detected_frames=len(measurements),
                canvas=[width, height], eye_distance_px_percentiles=np.percentile(
                    np.asarray(measurements)[:, 0], [10, 50, 90]).tolist(),
                median_eye_midpoint_px=[median(row[i] for row in measurements) for i in (1, 2)],
                blur="unchanged", color="unchanged", noise="unchanged", compression="lossless cache")


def sample_video(path, start):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps < FPS:
        capture.release()
        raise ValueError(f"Source FPS is too low: {path.name}")
    first = round(start * fps)
    indices = [round((start + index / FPS) * fps) for index in range(FRAMES)]
    frames = []
    try:
        if first:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for index in range(first, indices[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Failed to decode frame {index} of {path.name}")
            if index in indices:
                frames.append((frame, index / fps))
    finally:
        capture.release()
    return frames


def spatial_frames(frames, measurements, settings):
    width, height = settings["canvas"]
    valid = [value for value in measurements if value]
    if len(valid) < FRAMES // 2:
        raise ValueError("Insufficient face detections to match geometry")
    eyes, x, y = [median(row[index] for row in valid) for index in range(3)]
    target = settings["eye_distance_px_percentiles"][1]
    tx, ty = settings["median_eye_midpoint_px"]
    scale = target / eyes
    height_in, width_in = frames[0][0].shape[:2]
    new_w, new_h = round(width_in * scale), round(height_in * scale)
    left, top = round(tx - x * scale), round(ty - y * scale)
    src_x, src_y = max(0, -left), max(0, -top)
    dst_x, dst_y = max(0, left), max(0, top)
    copy_w = min(width - dst_x, new_w - src_x)
    copy_h = min(height - dst_y, new_h - src_y)
    if min(copy_w, copy_h) < 1:
        raise ValueError("Face alignment placed the source outside the canvas")
    output = []
    for frame, _ in frames:
        resized = cv2.resize(frame, (new_w, new_h),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        canvas = np.full((height, width, 3), 114, dtype=np.uint8)
        canvas[dst_y:dst_y + copy_h, dst_x:dst_x + copy_w] = resized[src_y:src_y + copy_h, src_x:src_x + copy_w]
        output.append(canvas)
    return output, dict(source_eye_distance_px=eyes, source_detection_frames=len(valid), scale=scale,
                        padded_fraction=1 - copy_w * copy_h / (width * height))


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    dataset = read_json(args.manifest)
    source = cv2.FaceDetectorYN.create(str(args.yunet), "", (640, 480), .6, .3, 5000)
    settings = profile(args, source)
    settings["yunet_sha256"] = sha256(args.yunet)
    write_json(args.out / "profile.json", settings)
    quality_rows = []
    for row in dataset["clips"]:
        original = args.clips / f"{row['source_index']}.mp4"
        if sha256(original) != row["sha256"]:
            raise ValueError(f"Source fingerprint changed: {row['id']}")
        assert_source({"source_sha256": row["sha256"]}, dataset["permission_records"])
        frames = sample_video(original, row["start_s"])
        measurements = [face_measurement(frame, source) for frame, _ in frames]
        proxy, quality = spatial_frames(frames, measurements, settings)
        folder = args.out / row["id"]
        folder.mkdir()
        write_json(folder / "times.json", [timestamp for _, timestamp in frames])
        for condition, values in zip(CONDITIONS, ([frame for frame, _ in frames], proxy)):
            for idx, frame in enumerate(values):
                path = folder / f"{condition}-{idx:02}.png"
                if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Failed to write {path}")
        quality_rows.append(dict(clip=row["id"], **quality))
    write_json(args.out / "quality.json", quality_rows)


def score(args):
    factories = {
        "nano": lambda: NanoRuntime(args.bundle, ort_threads=args.threads, providers=("cpu",),
                                    target_policy="largest_face"),
        "daepil": lambda: DaepilRuntime(args.bundle, threads=args.threads),
        "clip": lambda: ClipCropRuntime(args.bundle, threads=args.threads),
        "yolo": lambda: SingleStageYoloRuntime(args.bundle, threads=args.threads),
    }
    if args.runtime == "clip":
        metadata = read_json(args.bundle / "bundle.json")
        for name, key in (("classifier.onnx", "classifier_sha256"),
                          ("yoloe-26n-seg.onnx", "detector_sha256")):
            if metadata[key] and sha256(args.bundle / name) != metadata[key]:
                raise ValueError(f"Bundle fingerprint changed: {name}")
    runtime = factories[args.runtime]()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out.with_suffix(".model.json"), {key: value for key, value in runtime.info.items()
                                                   if key != "bundle"})
    with args.out.open("x") as stream, args.out.with_suffix(".frames.jsonl").open("x") as frame_log:
        for row in read_json(args.manifest)["clips"]:
            folder = args.frames / row["id"]
            times = read_json(folder / "times.json")
            for condition in CONDITIONS:
                policies = {"vote": TemporalVote(), "ema": TemporalEMA()}
                for index, source_time in enumerate(times):
                    image = cv2.imread(str(folder / f"{condition}-{index:02}.png"))
                    result = runtime.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    frame_log.write(json.dumps(dict(
                        clip=row["id"], condition=condition, frame=index, source_time_s=source_time,
                        camera_probability=result["camera_probability"], reason=result["reason"])) + "\n")
                    for identifier, policy in policies.items():
                        state = policy.update(result["camera_probability"], index / FPS,
                                              result.get("estimated_glasses_box"))
                        if index == FRAMES - 1:
                            row_value = dict(model=args.model, clip=row["id"], product=row["product"],
                                             domain=row["domain"], truth=row["truth"], condition=condition,
                                             rule=identifier, prediction=state["state"] if state["state"] in CLASSES else "abstain",
                                             valid_window_frames=state["n_frames"])
                            stream.write(json.dumps(row_value) + "\n")
                    stream.flush()


def summarize(args):
    rows = [json.loads(line) for path in args.logs for line in path.read_text().splitlines()]
    metrics = []
    for model in sorted({row["model"] for row in rows}):
        for condition in CONDITIONS:
            for rule in ("vote", "ema"):
                matched = [r for r in rows if (r["model"], r["condition"], r["rule"]) == (model, condition, rule)]
                if len(matched) != 40 or len({r["clip"] for r in matched}) != 40:
                    raise ValueError(f"Missing or duplicate predictions: {model} {condition} {rule}")
                for domain in ("all", "seen", "ood"):
                    subset = [r for r in matched if domain == "all" or r["domain"] == domain]
                    cm = [[sum(r["truth"] == truth and r["prediction"] == pred for r in subset)
                           for pred in CLASSES + ["abstain"]] for truth in CLASSES]
                    expected = {"all": 20, "seen": 16, "ood": 4}[domain]
                    if [sum(row) for row in cm] != [expected, expected]:
                        raise ValueError(f"Unexpected class support in {domain}")
                    per_class = {}
                    for index, label in enumerate(CLASSES):
                        tp = cm[index][index]
                        fp = cm[1 - index][index]
                        fn = sum(cm[index]) - tp
                        per_class[label] = dict(precision=tp / (tp + fp) if tp + fp else 0.,
                                                recall=tp / (tp + fn),
                                                f1=2 * tp / (2 * tp + fp + fn))
                    n = len(subset)
                    metrics.append(dict(model=model, condition=condition, rule=rule, domain=domain, n=n,
                                        accuracy=(cm[0][0] + cm[1][1]) / n,
                                        macro_f1=sum(r["f1"] for r in per_class.values()) / 2,
                                        camera_recall=per_class[CLASSES[1]]["recall"],
                                        false_positive_rate=cm[0][1] / sum(cm[0]),
                                        coverage=1 - (cm[0][2] + cm[1][2]) / n,
                                        confusion_matrix=cm, per_class=per_class, loss=None))
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "summary.json", dict(class_order=CLASSES, prediction_order=CLASSES + ["abstain"],
                                               metrics=metrics))
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        keys = [key for key in metrics[0] if key not in {"confusion_matrix", "per_class", "loss"}]
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics)


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler, paths in [
        ("prepare", prepare, ("clips", "manifest", "nano_frames", "nano_manifest", "yunet", "out")),
        ("score", score, ("frames", "manifest", "bundle", "out")),
        ("summarize", summarize, ("out",)),
    ]:
        command = commands.add_parser(name)
        command.set_defaults(handler=handler)
        for path in paths:
            command.add_argument("--" + path.replace("_", "-"), required=True, type=Path)
        if name == "score":
            command.add_argument("--model", required=True)
            command.add_argument("--runtime", required=True, choices=["nano", "daepil", "clip", "yolo"])
            command.add_argument("--threads", type=int, default=4)
        if name == "summarize":
            command.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
