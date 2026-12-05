"""Fold constants with ONNX Runtime's basic optimizer for old TensorRT parsers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    config.optimized_model_filepath = str(args.out)
    original = ort.InferenceSession(str(args.source), config, providers=["CPUExecutionProvider"])
    graph = onnx.load(str(args.out))
    if any(n.domain not in ("", "ai.onnx") for n in graph.graph.node):
        raise ValueError("Optimizer produced nonstandard operators")
    onnx.checker.check_model(graph, full_check=True)
    config.optimized_model_filepath = ""
    config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    before = ort.InferenceSession(str(args.source), config, providers=["CPUExecutionProvider"])
    after = ort.InferenceSession(str(args.out), config, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    error = 0.
    assert [(x.name, x.shape, x.type) for x in original.get_inputs()] == [
        (x.name, x.shape, x.type) for x in after.get_inputs()]
    for case in range(6):
        feeds = {}
        for item in original.get_inputs():
            shape = item.shape
            if item.type == "tensor(int64)" and item.name == "pixel_mask":
                value = np.ones(shape, dtype=np.int64)
                value[:, -(case + 1) * 10:, :] = 0
            elif item.type == "tensor(float)":
                value = rng.random(shape).astype(np.float32)
                if item.name in ("global_image", "parts"):
                    value *= 255
                if item.name == "valid":
                    value = rng.integers(0, 2, size=shape).astype(np.float32)
            else:
                raise ValueError("Unexpected input " + item.name)
            feeds[item.name] = value
        for ref, test in zip(before.run(None, feeds), after.run(None, feeds)):
            np.testing.assert_allclose(test, ref, atol=1e-4, rtol=1e-5)
            error = max(error, float(np.max(np.abs(test - ref))))
    print(json.dumps(dict(input_sha256=sha(args.source), folded_sha256=sha(args.out),
                          cases=6, max_output_abs_error=error), indent=2))


if __name__ == "__main__":
    main()
