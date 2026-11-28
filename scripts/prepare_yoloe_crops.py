"""Record reproducible eyeglasses crops from a prompted YOLOE-26n detector."""

import argparse
import importlib.metadata
import subprocess
import sys
from contextlib import chdir
from datetime import datetime, timezone
from math import ceil, floor
from pathlib import Path

from pipeline.records import append_jsonl, provenance, sha256, write_json
from scripts.evaluate_mobileclip_zero_shot import CHECKSUMS, DATASET, REVISION

DETECTOR_SHA = "1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b"
PROMPT = "eyeglasses"
CONFIDENCE = 0.15
PADDING = 0.20
BATCH_SIZE = 8


def square_crop(box, size):
    width, height = size
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError("Detection is outside the source image.")
    side = min(width, height, ceil(max(x1 - x0, y1 - y0) * (1 + PADDING)))
    left = max(0, min(width - side, floor((x0 + x1 - side) / 2)))
    top = max(0, min(height - side, floor((y0 + y1 - side) / 2)))
    return [left, top, left + side, top + side]


def configure_detector(models):
    from ultralytics import YOLOE

    checkpoint = models / "yoloe-26n-seg.pt"
    if sha256(checkpoint) != DETECTOR_SHA:
        raise ValueError("YOLOE checkpoint checksum mismatch.")
    detector = YOLOE(str(checkpoint))
    version = importlib.metadata.version("ultralytics")
    profile = models / f"yoloe-26n-eyeglasses-{version}.npz"
    if profile.is_file():
        detector.load_prompt_embeddings(str(profile))
    else:
        with chdir(models):
            detector.set_classes([PROMPT])
        detector.save_prompt_embeddings(str(profile))
    return detector, profile, version


def crop_rows(detector, rows, run):
    from PIL import Image

    crops = run / "crops"
    crops.mkdir()
    manifest = {}
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        results = detector.predict([row["path"] for row in batch], imgsz=640, device=0,
                                   conf=CONFIDENCE, verbose=False)
        for row, prediction in zip(batch, results, strict=True):
            entry = {"found": False, "label": row["label"], "source_sha256": row["image_sha256"]}
            boxes = prediction.boxes
            if boxes is not None and len(boxes):
                best = int(boxes.conf.argmax())
                box = boxes.xyxy[best].tolist()
                with Image.open(row["path"]) as picture:
                    crop = square_crop(box, picture.size)
                    path = crops / f"{row['sample_id']}.png"
                    picture.convert("RGB").crop(crop).save(path)
                entry.update(found=True, confidence=float(boxes.conf[best]),
                             detector_xyxy=box, crop_xyxy=crop, path=str(path))
            manifest[row["sample_id"]] = entry
        progress = {"processed": len(manifest), "total": len(rows),
                    "found": sum(entry["found"] for entry in manifest.values())}
        append_jsonl(run / "progress.jsonl", progress)
        print(f"Crops {progress['processed']}/{progress['total']} (found {progress['found']})", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Test four training images and cache text prompts.")
    args = parser.parse_args()
    from pipeline.data import prepare
    import torch

    root = args.root.resolve()
    release = root / "datasets" / DATASET.split("/", 1)[1]
    if not torch.cuda.is_available() or sha256(release / "SHA256SUMS") != CHECKSUMS:
        raise RuntimeError("The experiment requires CUDA and the pinned dataset release.")
    prepared = prepare(release, root / "cache" / "decoded")
    split = "train" if args.smoke else "validation"
    rows = prepared["rows"][split]
    if args.smoke:
        ordinary = [row for row in rows if row["label"] == 0][:2]
        camera = [row for row in rows if row["label"] == 1][:2]
        rows = ordinary + camera
    started = datetime.now(timezone.utc)
    run = root / "runs" / f"yoloe-crops-{split}-{started:%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    print(f"Crop run: {run}", flush=True)
    status = {"state": "running", "started_at": started.isoformat()}
    write_json(run / "status.json", status)
    try:
        torch.manual_seed(42)
        detector, profile, version = configure_detector(root / "models")
        config = dict(method="yoloe_crop", dataset_id=DATASET, dataset_revision=REVISION, seed=42,
                      split=split, detector="YOLOE-26n segmentation", text_prompt=PROMPT,
                      checkpoint_sha256=DETECTOR_SHA, prompt_profile_sha256=sha256(profile),
                      ultralytics=version, imgsz=640, confidence=CONFIDENCE, square_padding=PADDING)
        write_json(run / "provenance.json", provenance(config))
        write_json(run / "data-audit.json", prepared["audit"])
        write_json(run / "runtime.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name()})
        with (run / "pip-freeze.txt").open("wb") as stream:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
        entries = crop_rows(detector, rows, run)
        write_json(run / "crop-manifest.json", {"config": config, "entries": entries})
        status["state"] = "completed"
    except BaseException as error:
        status.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(run / "status.json", {**status, "ended_at": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
