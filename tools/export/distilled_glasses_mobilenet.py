"""Package a pilot student for Nano and check ONNX against PyTorch."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch

from camera_glasses.experiments.records import sha256
from camera_glasses.training.mobilenet import model
from tools.export.mobilenet import RawInput


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "template", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for source in args.template.glob("face_detection_yunet*.onnx"):
        shutil.copy2(source, args.out / source.name)
    manifest = json.loads((args.template / "manifest.json").read_text())
    network = model(False)
    network.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    network = RawInput(network).eval()
    images = np.load(args.cache / "roi_crop.npy", mmap_mode="r")
    rows = json.loads((args.cache / "metadata.json").read_text())["rows"]
    indices = [i for i, row in enumerate(rows) if row["split"] == "validation"][:10]
    value = np.array(images[indices[0]:indices[0] + 1], copy=True)
    path = args.out / "model.onnx"
    torch.onnx.export(network, torch.from_numpy(value), str(path), dynamo=False,
                      input_names=["global_image"], output_names=["logits"], opset_version=13)
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    checks = []
    for i in indices:
        value = np.array(images[i:i + 1], copy=True)
        with torch.no_grad():
            expected = network(torch.from_numpy(value)).numpy()
        actual = session.run(None, {"global_image": value})[0]
        difference = float(np.abs(expected - actual).max())
        if difference >= .002 or actual.argmax() != expected.argmax():
            raise ValueError(f"ONNX parity failed on validation index {i}")
        checks.append(difference)
    manifest.update(display_name="MobileNetV3-Small " + args.out.name,
                    model_sha256=sha256(path), source_checkpoint_sha256=sha256(args.checkpoint),
                    selection="Short distillation control", jetson_validation="pending")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.out / "parity.json").write_text(json.dumps(dict(samples=len(checks), max_logit_error=max(checks))) + "\n")


if __name__ == "__main__":
    main()
