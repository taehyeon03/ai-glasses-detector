"""Paired input interventions on authorized camera-glasses evaluation frames."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from hw.nano_runtime import NanoRuntime, sha256
from tools.evaluation.paired_video_quality import face_measurement, sample_video

ROOT = Path("/mnt/data/ai-glasses-research")
REPO = Path.cwd()
CLIPS = ROOT / "clips11-eval-20261203/clips11/clips"
BUNDLES = ROOT / "clips11-eval-20261203/bundles"
N1 = ROOT / "live-ordinary-raw-20261203/frames"
MODELS = {"dino_max": "nano-dino-max-s42", "detr_wide": "nano-detr-wide-roi-s42",
          "dino_mean": "nano-dino-mean-linear-s42"}


def prepare(frame, eyes, x, y, target, shift=0):
    scale = target / eyes
    matrix = np.float32([[scale, 0, 320 + shift - scale*x], [0, scale, 200 - scale*y]])
    return cv2.warpAffine(frame, matrix, (640, 480), borderValue=(114, 114, 114))


def conditions(frame, measurement):
    eyes, x, y = measurement
    reference = prepare(frame, eyes, x, y, 85.)
    return {"native": frame, "reference_85px": reference,
            "small_45px": prepare(frame, eyes, x, y, 45.7),
            "blur_85px": cv2.GaussianBlur(reference, (0, 0), 1.4),
            "shift_85px": prepare(frame, eyes, x, y, 85., shift=40)}


def dataset():
    with (REPO/"data_manifests/video/direct_recording_clips_20261203.csv").open() as stream:
        for row in csv.DictReader(stream):
            path = CLIPS/row["file"]
            assert sha256(path) == row["clip_sha256"]
            for index, (frame, _) in enumerate(sample_video(path, 0.)[::2]):
                yield "direct", path.stem, index, row["label"], frame
    manifest = json.loads((REPO/"data_manifests/video/nano_live_ordinary_20261203.json").read_text())
    for index in np.linspace(0, len(manifest["frames"])-1, 32).astype(int):
        row = manifest["frames"][index]
        path = N1/row["name"]
        assert sha256(path) == row["sha256"]
        frame = cv2.imread(str(path))
        assert frame is not None
        yield "nano_n1", "n1", int(index), "ordinary_glasses", frame


def main():
    cv2.setNumThreads(1)
    runtimes = {name: NanoRuntime(BUNDLES/bundle, providers=("cpu",), ort_threads=3,
                                  target_policy="largest_face") for name, bundle in MODELS.items()}
    info = {k: {field: value for field, value in v.info.items() if field != "bundle"}
            for k, v in runtimes.items()}
    Path("model-provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    detector = cv2.FaceDetectorYN.create(str(BUNDLES/MODELS["dino_max"]/"face_detection_yunet_2023mar.onnx"),
                                        "", (640,480), .6, .3, 5000)
    rows = []
    with Path("frame-scores.jsonl").open("x") as f:
        for group, clip, index, truth, frame in dataset():
            measurement = face_measurement(frame, detector)
            edits = conditions(frame, measurement) if measurement and measurement[0] > 0 else {"native": frame}
            for condition, example in edits.items():
                rgb = cv2.cvtColor(example, cv2.COLOR_BGR2RGB)
                for name, runtime in runtimes.items():
                    result = runtime.predict(rgb)
                    row = dict(group=group, clip=clip, frame=index, truth=truth, condition=condition,
                               model=name, native_eye_px=measurement[0] if measurement else None,
                               score=result["camera_probability"], reason=result["reason"])
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
            f.flush()
    groups = []
    for model in MODELS:
        for group in ("direct","nano_n1"):
            for truth in ("ordinary_glasses","camera_glasses"):
                source = [r for r in rows if (model, group, truth) == (r["model"],r["group"],r["truth"])]
                native = {(r["clip"],r["frame"]):r["score"] for r in source if r["condition"]=="native"}
                reference = {(r["clip"],r["frame"]):r["score"] for r in source if r["condition"]=="reference_85px"}
                for condition in ("native","reference_85px","small_45px","blur_85px","shift_85px"):
                    matching = [r for r in source if r["condition"]==condition]
                    if not matching:
                        continue
                    scores = [r["score"] for r in matching if r["score"] is not None]
                    paired = [(reference[(r["clip"],r["frame"])],r["score"]) for r in matching
                              if (r["clip"],r["frame"]) in reference and
                              reference[(r["clip"],r["frame"])] is not None and r["score"] is not None]
                    groups.append(dict(model=model, group=group, truth=truth, condition=condition,
                                       total_native=len(native), tested=len(matching), scored=len(scores),
                                       positives_at_05=sum(s>=.5 for s in scores), pairs=len(paired),
                                       median_delta_vs_reference=float(np.median([b-a for a,b in paired])) if paired else None,
                                       flip_vs_reference=sum((a>=.5)!=(b>=.5) for a,b in paired)))
    Path("summary.json").write_text(json.dumps(groups, indent=2) + "\n")


if __name__ == "__main__":
    main()
