"""Quantize constant MatMul weights in a fixed-shape ONNX classifier bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def resolve_weight_aliases(model):
    graph = model.graph
    constants = {item.name: item.name for item in graph.initializer}
    removable = []
    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = constants.get(name, name)
        if node.op_type == "Identity" and node.input[0] in constants:
            constants[node.output[0]] = node.input[0]
            removable.append(node)
    outputs = {item.name for item in graph.output}
    for node in removable:
        if node.output[0] not in outputs:
            graph.node.remove(node)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    source_model = args.source / "model.onnx"
    manifest = json.loads((args.source / "manifest.json").read_text())
    original_hash = hashlib.sha256(source_model.read_bytes()).hexdigest()
    if manifest["model_sha256"] != original_hash:
        parser.error("Source bundle checksum mismatch")
    args.target.mkdir(parents=True)
    target_model = args.target / "model.onnx"
    model = onnx.load(source_model)
    resolve_weight_aliases(model)
    with tempfile.TemporaryDirectory() as tmp:
        normalized = Path(tmp) / "aliased.onnx"
        onnx.save(model, normalized)
        quantize_dynamic(
            normalized, target_model,
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul"],
            extra_options={"MatMulConstBOnly": True},
        )
    onnx.checker.check_model(str(target_model))
    for reference in args.source.glob("face_detection_yunet*.onnx"):
        shutil.copy2(reference, args.target / reference.name)
    manifest.update(
        model_sha256=hashlib.sha256(target_model.read_bytes()).hexdigest(),
        quantization="dynamic_matmul_quint8_constant_weights",
        original_model_sha256=original_hash,
    )
    (args.target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("{} -> {} bytes".format(source_model.stat().st_size, target_model.stat().st_size))


if __name__ == "__main__":
    main()
