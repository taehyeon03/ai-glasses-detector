"""Make two narrowly scoped TensorRT 8 graph adaptations and check CPU parity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper
import onnxruntime as ort


def float_pixel_inputs(graph):
    views = {"Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Identity"}
    converted = []
    for item in graph.input:
        if item.type.tensor_type.elem_type != T.UINT8:
            continue
        names = {item.name}
        for node in graph.node:
            if names.intersection(node.input):
                if node.op_type in views and node.input[0] in names:
                    names.update(node.output)
                elif node.op_type != "Cast" or not any(a.name == "to" and a.i == T.FLOAT for a in node.attribute):
                    raise ValueError("Unsupported uint8 pixel consumer: " + node.name)
        if names.intersection(v.name for v in graph.output):
            raise ValueError("Refusing to change a public output")
        item.type.tensor_type.elem_type = T.FLOAT
        for value in graph.value_info:
            if value.name in names:
                value.type.tensor_type.elem_type = T.FLOAT
        converted.append(item.name)
    return converted


def bool_gather(graph):
    types = {item.name: item.type.tensor_type.elem_type
             for item in [*graph.input, *graph.output, *graph.value_info]}
    nodes, converted = [], []
    for node in graph.node:
        if node.op_type == "Gather" and types.get(node.input[0]) == T.BOOL:
            name = node.output[0]
            cast_in, cast_out = name + "__trt_int_input", name + "__trt_int_output"
            nodes.append(helper.make_node("Cast", [node.input[0]], [cast_in], to=T.INT32))
            node.input[0], node.output[0] = cast_in, cast_out
            nodes.extend((node, helper.make_node("Cast", [cast_out], [name], to=T.BOOL)))
            converted.append(node.name)
        else:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    return converted


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--mode", choices=["float-pixels", "bool-gather"], required=True)
    a = p.parse_args()
    original = onnx.load(str(a.source))
    saved_inputs = [(i.name, i.type.tensor_type.elem_type,
                     tuple(d.dim_value for d in i.type.tensor_type.shape.dim)) for i in original.graph.input]
    adapted = onnx.shape_inference.infer_shapes(original, data_prop=True)
    changed = (float_pixel_inputs(adapted.graph) if a.mode == "float-pixels" else bool_gather(adapted.graph))
    assert changed and all(all(shape) for _, _, shape in saved_inputs)
    onnx.checker.check_model(adapted, full_check=True)
    onnx.save(adapted, str(a.destination))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
                for path in (a.source, a.destination)]
    rng = np.random.default_rng(42)
    errors = []
    for n in range(6):
        feeds = {}
        for name, dtype, shape in saved_inputs:
            if dtype == T.UINT8:
                value = rng.integers(0, 256, size=shape, dtype=np.uint8)
            elif dtype == T.FLOAT:
                value = (rng.random(shape) * 255).astype(np.float32) if name == "global_image" else rng.random(shape).astype(np.float32)
                if name == "valid":
                    value = rng.integers(0, 2, size=shape).astype(np.float32)
            elif dtype == T.INT64 and name == "pixel_mask":
                value = np.ones(shape, dtype=np.int64)
                value[:, -(n + 1) * 12:, :] = 0
            else:
                raise ValueError("Unexpected input " + name)
            feeds[name] = value
        revised = {key: value.astype(np.float32) if a.mode == "float-pixels" and key in changed else value
                   for key, value in feeds.items()}
        for expected, actual in zip(sessions[0].run(None, feeds), sessions[1].run(None, revised)):
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
            errors.append(float(np.max(np.abs(actual - expected))))
    print(json.dumps(dict(mode=a.mode, changed=changed, original_sha256=sha(a.source),
                          adapted_sha256=sha(a.destination), parity_inputs=6,
                          max_output_abs_error=max(errors)), indent=2))


if __name__ == "__main__":
    main()
