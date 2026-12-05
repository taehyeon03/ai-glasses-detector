"""Replace static Flatten shapes that the old TensorRT parser misreads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    paths = parser.parse_args()
    model = onnx.shape_inference.infer_shapes(onnx.load(str(paths.source)), data_prop=True)
    graph = model.graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in graph.value_info}
    nodes, names = [], []
    for node in graph.node:
        shape = shapes.get(node.output[0])
        if node.op_type == "Flatten" and shape and all(shape):
            constant = node.output[0] + "__static_reshape"
            graph.initializer.append(numpy_helper.from_array(np.array(shape, dtype=np.int64), name=constant))
            nodes.append(helper.make_node("Reshape", [node.input[0], constant], node.output, name=node.name))
            names.append(node.name)
        else:
            nodes.append(node)
    assert names
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(paths.out))
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(p), config, providers=["CPUExecutionProvider"])
                for p in (paths.source, paths.out)]
    rng = np.random.default_rng(42)
    error = 0.
    for i in range(6):
        feed = {}
        for item in sessions[0].get_inputs():
            if item.type == "tensor(int64)":
                feed[item.name] = np.ones(item.shape, dtype=np.int64)
                feed[item.name][:, -(i + 1) * 10:, :] = 0
            else:
                feed[item.name] = rng.random(item.shape).astype(np.float32)
        expected, observed = [s.run(None, feed) for s in sessions]
        for x, y in zip(expected, observed):
            np.testing.assert_allclose(x, y, atol=1e-5, rtol=1e-5)
            error = max(error, float(np.max(np.abs(x - y))))
    print(json.dumps(dict(nodes=names, parity_cases=6, max_error=error,
                          input_sha256=hashlib.sha256(paths.source.read_bytes()).hexdigest(),
                          output_sha256=hashlib.sha256(paths.out.read_bytes()).hexdigest()), indent=2))

if __name__ == "__main__":
    main()
