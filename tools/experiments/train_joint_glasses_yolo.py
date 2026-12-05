"""Fit a short three-class pilot using the original-image part coordinates."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "parts", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--without-parts", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    dataset = out / "dataset"
    parts = {row["sample_id"]: row for row in map(json.loads, args.parts.read_text().splitlines())}
    counts = Counter()
    for split, limit in (("train", 1536), ("val", 384), ("test", None)):
        images = dataset / "images" / split
        labels = dataset / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        candidates = sorted((args.base / "images" / split).iterdir())
        random.Random(42).shuffle(candidates)
        for image in candidates[:limit]:
            source_label = args.base / "labels" / split / (image.stem + ".txt")
            label = source_label.read_text().strip() if source_label.exists() else ""
            if not label:
                counts[split + "_no_glasses_box"] += 1
            row = parts.get(image.stem)
            if row and row["split"] != {"val": "validation"}.get(split, split):
                if row["split"] != split:
                    raise ValueError(f"Split mismatch for {image.stem}: {row['split']}")
            boxes = row["parts"] if row and split != "test" and not args.without_parts else []
            lines = [label] if label else []
            if boxes:
                with Image.open(image) as original:
                    width, height = original.size
                for part in boxes:
                    x1, y1, x2, y2 = part["box_in_original"]
                    x1, x2 = max(0, x1), min(width, x2)
                    y1, y2 = max(0, y1), min(height, y2)
                    if x2 > x1 and y2 > y1:
                        lines.append(f"2 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
                        counts[split + "_part_boxes"] += 1
            link = images / image.name
            if not link.exists():
                link.symlink_to(image.resolve())
            elif link.resolve() != image.resolve():
                raise ValueError(f"Unexpected existing path: {link}")
            (labels / (image.stem + ".txt")).write_text("\n".join(lines) + "\n")
            counts[split] += 1
    yaml = dataset / "data.yaml"
    classes = ["ordinary_glasses", "camera_glasses"]
    if not args.without_parts:
        classes.append("camera_part")
    yaml.write_text(f"path: {dataset}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {json.dumps(classes)}\n")
    (out / "data_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    model = YOLO(str(args.checkpoint))
    model.train(data=str(yaml), epochs=args.epochs, imgsz=640, batch=24, device=0,
                workers=6, seed=42, project=str(out), name="fit", exist_ok=True,
                lr0=0.001, optimizer="AdamW", mosaic=0, plots=False, amp=True)
    YOLO(str(out / "fit/weights/best.pt")).export(format="onnx", imgsz=640, opset=12, device="cpu", simplify=False)


if __name__ == "__main__":
    main()
