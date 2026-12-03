"""Prepare a PC model bundle for the Jetson Nano.

    python scripts/make_nano_bundle.py ~/.local/share/ai-glasses-models/BUNDLE --out nano-BUNDLE

What it does (the original bundle is not modified):
1. Copies manifest.json, model.onnx and YuNet into a new folder.
2. Writes face_detection_yunet_2023mar_224.onnx for onnxruntime on JetPack 4.6.
3. TensorRT 8.2 cannot take uint8 network inputs. When a uint8 input only feeds Cast nodes,
   the input is changed to float32. The runtime then sends the same pixel values as float32.
4. Checks that the new model gives the same logits as the original on random inputs.
5. Records both hashes in manifest.json (model_sha256 is the new file).

Needs `onnx` and `onnxruntime` on the PC.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_yunet_224 import make_static  # noqa: E402

YUNET = "face_detection_yunet_2023mar.onnx"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def float_inputs(source, target):
    import onnx
    from onnx import TensorProto
    model = onnx.load(str(source))
    changed = []
    for item in model.graph.input:
        if item.type.tensor_type.elem_type != TensorProto.UINT8:
            continue
        users = [node for node in model.graph.node if item.name in node.input]
        if users and all(node.op_type == "Cast" for node in users):
            item.type.tensor_type.elem_type = TensorProto.FLOAT
            changed.append(item.name)
        else:
            print("warning: uint8 input {} feeds {}; left unchanged".format(
                item.name, sorted({node.op_type for node in users})))
    onnx.checker.check_model(model)
    onnx.save(model, str(target))
    opsets = {entry.domain or "ai.onnx": entry.version for entry in model.opset_import}
    return changed, opsets


def parity(original, converted, runs=5):
    import numpy as np
    import onnxruntime as ort
    a = ort.InferenceSession(str(original), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(runs):
        feed_a, feed_b = {}, {}
        for item in a.get_inputs():
            shape = [d if isinstance(d, int) else 1 for d in item.shape]
            if item.type == "tensor(uint8)":
                value = rng.integers(0, 256, shape, dtype=np.uint8)
            elif item.type == "tensor(int64)":
                value = rng.integers(0, 2, shape, dtype=np.int64)
            elif item.type == "tensor(int32)":
                value = rng.integers(0, 2, shape, dtype=np.int32)
            elif item.type == "tensor(bool)":
                value = rng.integers(0, 2, shape, dtype=np.int8).astype(bool)
            else:
                value = rng.random(shape, dtype=np.float32)
            feed_a[item.name] = value
        for item in b.get_inputs():
            value = feed_a[item.name]
            feed_b[item.name] = value.astype(np.float32) if item.type == "tensor(float)" else value
        out_a = a.run(None, feed_a)[0]
        out_b = b.run(None, feed_b)[0]
        worst = max(worst, float(np.abs(out_a - out_b).max()))
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, out = Path(args.bundle), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / "manifest.json").read_text())
    if sha256(source / "model.onnx") != manifest["model_sha256"]:
        raise SystemExit("model.onnx does not match the bundle manifest")
    shutil.copy2(str(source / YUNET), str(out / YUNET))
    make_static(out / YUNET, out / "face_detection_yunet_2023mar_224.onnx")
    changed, opsets = float_inputs(source / "model.onnx", out / "model.onnx")
    worst = parity(source / "model.onnx", out / "model.onnx")
    print("float32 inputs:", changed or "none", "| opsets:", opsets, "| max logit difference:", worst)
    if worst > 1e-4:
        raise SystemExit("converted model differs from the original")
    manifest.update(model_sha256=sha256(out / "model.onnx"), original_model_sha256=sha256(source / "model.onnx"),
                    original_bundle=str(source.resolve()), nano_float_inputs=changed,
                    nano_parity_max_abs_logit=worst, onnx_opsets=opsets)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", out, "-> copy this folder to the Nano")


if __name__ == "__main__":
    main()
