"""Use a float pixel input on TensorRT versions that reject uint8 inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    graph = onnx.load(str(a.model))
    if len(graph.graph.input) != 1:
        p.error("The model must have exactly one input")
    inp = graph.graph.input[0]
    casts = [node for node in graph.graph.node if inp.name in node.input]
    if inp.type.tensor_type.elem_type != TensorProto.UINT8 or not casts or any(
        n.op_type != "Cast" or not any(v.name == "to" and v.i == TensorProto.FLOAT for v in n.attribute)
        for n in casts
    ):
        p.error("Expected a uint8 input consumed only by casts to float")
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    assert all(shape)
    name = inp.name
    inp.type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.checker.check_model(graph)
    onnx.save(graph, str(a.out))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    original = ort.InferenceSession(str(a.model), opts, providers=["CPUExecutionProvider"])
    rewritten = ort.InferenceSession(str(a.out), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    errors = []
    for _ in range(10):
        u8 = rng.integers(0, 256, size=shape, dtype=np.uint8)
        for expected, actual in zip(original.run(None, {name: u8}),
                                    rewritten.run(None, {name: u8.astype(np.float32)})):
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
            errors.append(float(np.max(np.abs(actual - expected))))
    print(json.dumps(dict(original_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                          float_sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(),
                          io_parity_inputs=10, max_logit_diff=max(errors))))


if __name__ == "__main__":
    main()
