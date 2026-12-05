"""How much do camera-like colour shifts change the bundle's predictions?

    python -m tools.evaluation.color_sensitivity --bundle ~/.local/share/ai-glasses-models/pilot-dinov2_frozen_mil-s42 \
        --dataset DATASET_ROOT --per-class 150 --runs runs

The same test images are scored once as they are and once per colour shift.
Shifts mimic what a Jetson CSI camera (IMX219 + Argus ISP) does to colour:
white-balance tint, saturation, gamma, exposure, and a BGR/RGB channel swap.
Two corrections are also scored on top of the strongest tints:
- `grayworld`  per-frame grey-world white balance (equal channel means),
- `match`      per-channel mean/std matched to the training set statistics.

`--frames DIR` (optional) prints the channel statistics of camera frames you saved,
so they can be compared with the training set. Frames are only read, never copied.
No image is written by this script.
"""
import argparse
import io
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from camera_glasses.experiments.records import metrics, write_json

GAINS = {  # RGB channel gains
    "warm": (1.20, 1.00, 0.80),
    "cool": (0.82, 1.00, 1.20),
    "green": (0.88, 1.15, 0.88),
    "magenta": (1.15, 0.85, 1.15),
    "pink_strong": (1.35, 0.85, 1.05),
}


def gain(rgb, g):
    return np.clip(rgb.astype(np.float32) * np.asarray(g, np.float32), 0, 255).astype(np.uint8)


def saturation(rgb, s):
    x = rgb.astype(np.float32)
    gray = x @ np.array([.299, .587, .114], np.float32)
    return np.clip(gray[..., None] + s * (x - gray[..., None]), 0, 255).astype(np.uint8)


def gamma(rgb, g):
    return np.clip(255 * (rgb.astype(np.float32) / 255) ** g, 0, 255).astype(np.uint8)


def grayworld(rgb):
    x = rgb.astype(np.float32)
    means = x.reshape(-1, 3).mean(0)
    return np.clip(x * (means.mean() / np.maximum(means, 1)), 0, 255).astype(np.uint8)


def matcher(stats):
    mean, std = np.asarray(stats["mean"], np.float32), np.asarray(stats["std"], np.float32)

    def match(rgb):
        x = rgb.astype(np.float32).reshape(-1, 3)
        x = (x - x.mean(0)) / np.maximum(x.std(0), 1) * std + mean
        return np.clip(x, 0, 255).reshape(rgb.shape).astype(np.uint8)
    return match


def shifts(stats):
    match = matcher(stats)
    table = {"identity": lambda x: x, "bgr_swap": lambda x: x[..., ::-1].copy()}
    for name, g in GAINS.items():
        table["wb_" + name] = (lambda g: lambda x: gain(x, g))(g)
    table.update({
        "sat_0.6": lambda x: saturation(x, .6), "sat_1.4": lambda x: saturation(x, 1.4),
        "gamma_0.7": lambda x: gamma(x, .7), "gamma_1.4": lambda x: gamma(x, 1.4),
        "exposure_0.7": lambda x: gain(x, (.7, .7, .7)), "exposure_1.3": lambda x: gain(x, (1.3, 1.3, 1.3)),
        "grayscale": lambda x: saturation(x, 0.),
        "identity+grayworld": grayworld, "identity+match": match,
    })
    for name in ["magenta", "pink_strong", "green"]:
        g = GAINS[name]
        table["wb_{}+grayworld".format(name)] = (lambda g: lambda x: grayworld(gain(x, g)))(g)
        table["wb_{}+match".format(name)] = (lambda g: lambda x: match(gain(x, g)))(g)
    return table


def read_split(root, split):
    """Rows (label, sample_id, image bytes) from data/<split>-*.parquet; [] if that split is absent."""
    import pyarrow.parquet as pq
    rows = []
    for file in sorted((Path(root) / "data").glob("{}-*.parquet".format(split))):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=["label", "sample_id", "image"]):
            for row in batch.to_pylist():
                rows.append(dict(label=row["label"], sample_id=row["sample_id"], image=row["image"]["bytes"]))
    return rows


def channel_stats(sources, limit=400):
    total, sq, n = np.zeros(3), np.zeros(3), 0
    for source in sources[:limit]:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
            x = np.asarray(image.convert("RGB"), np.float64).reshape(-1, 3)
        total += x.sum(0); sq += (x ** 2).sum(0); n += len(x)
    mean = total / n
    return dict(mean=mean.round(2).tolist(), std=np.sqrt(sq / n - mean ** 2).round(2).tolist(), images=min(len(paths), limit))


def git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--dataset", required=True, help="dataset root with data/<split>-*.parquet (only the splits used are needed)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, default=150)
    parser.add_argument("--geometry", default="letterbox", choices=["letterbox", "stretch"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", help="folder of saved camera frames to compare channel statistics")
    parser.add_argument("--runs", default="runs")
    args = parser.parse_args()

    from camera_glasses.inference.onnx import Runtime

    started = datetime.now(timezone.utc)
    run = Path(args.runs) / "color-sensitivity-{}".format(started.strftime("%Y%m%dT%H%M%SZ"))
    run.mkdir(parents=True)
    config = dict(method="color_sensitivity", dataset_id="KTH03/camera-glasses-research-20261127",
                  dataset_revision="0d8cef1decdbd80bcce5aacd6f36a093c71af3cc", seed=args.seed,
                  bundle=str(args.bundle), split=args.split, per_class=args.per_class, geometry=args.geometry,
                  gains=GAINS)
    write_json(run / "status.json", dict(state="running"))
    write_json(run / "provenance.json", dict(git_commit=git("rev-parse", "HEAD"),
               git_dirty=bool(git("status", "--porcelain")), command=sys.argv, config=config,
               started_at=started.isoformat(), python=sys.version))

    rng = random.Random(args.seed)
    test = read_split(args.dataset, args.split)
    rows = []
    for label in (0, 1):
        pool = [r for r in test if r["label"] == label]
        rows += rng.sample(pool, min(args.per_class, len(pool)))
    reference = read_split(args.dataset, "train") or test
    train_stats = channel_stats([r["image"] for r in rng.sample(reference, min(400, len(reference)))])
    train_stats["source_split"] = "train" if reference is not test else args.split
    print("train RGB stats", train_stats, flush=True)
    frames_stats = None
    if args.frames:
        paths = sorted(p for p in Path(args.frames).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        frames_stats = channel_stats([str(p) for p in paths])
        print("camera frame RGB stats", frames_stats, flush=True)

    runtime = Runtime(args.bundle, geometry_policy=args.geometry)
    images = []
    for row in rows:
        with Image.open(io.BytesIO(row["image"])) as image:
            images.append(np.asarray(image.convert("RGB")))
    results, base = {}, None
    for name, transform in shifts(train_stats).items():
        t0 = time.time()
        probs = [runtime.predict(transform(img))["camera_probability"] for img in images]
        scored = [i for i, p in enumerate(probs) if p is not None]
        labels = [rows[i]["label"] for i in scored]
        preds = [int(probs[i] >= .5) for i in scored]
        p = np.array([probs[i] for i in scored])
        loss = float(-np.mean(np.log(np.clip(np.where(np.array(labels) == 1, p, 1 - p), 1e-7, 1))))
        result = dict(metrics(labels, preds, loss), missing_face=len(rows) - len(scored))
        if base is None:
            base = probs
        pairs = [(probs[i], base[i]) for i in range(len(rows)) if probs[i] is not None and base[i] is not None]
        result["mean_abs_prob_change"] = float(np.mean([abs(a - b) for a, b in pairs]))
        result["decision_flips"] = int(sum((a >= .5) != (b >= .5) for a, b in pairs))
        results[name] = result
        print("{:28s} F1={:.4f} FPR={:.3f} recall={:.3f} |dp|={:.3f} flips={} missing={} ({:.0f}s)".format(
            name, result["macro_f1"], result["false_positive_rate"], result["camera_recall"],
            result["mean_abs_prob_change"], result["decision_flips"], result["missing_face"], time.time() - t0), flush=True)

    write_json(run / "summary.json", dict(train_rgb_stats=train_stats, camera_frame_rgb_stats=frames_stats,
                                          n_images=len(rows), results=results))
    write_json(run / "status.json", dict(state="completed", finished_at=datetime.now(timezone.utc).isoformat()))
    print("saved", run)


if __name__ == "__main__":
    main()
