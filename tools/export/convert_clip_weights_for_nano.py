"""Reduce the CLIP graph's serialized weight precision for Nano's memory budget."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    model = onnx.load(str(a.source))
    # Keep normalization, attention probability, and logit exponent calculations in float32.
    protected = ["ReduceMean", "Pow", "Sqrt", "Div", "Softmax", "Exp", "LayerNormalization", "Clip"]
    revised = convert_float_to_float16(model, keep_io_types=True, op_block_list=protected)
    known = {v.name for v in [*revised.graph.input, *revised.graph.initializer]}
    ordered, remaining = [], list(revised.graph.node)
    while remaining:
        later = []
        for node in remaining:
            if all(not name or name in known for name in node.input):
                ordered.append(node)
                known.update(node.output)
            else:
                later.append(node)
        if len(later) == len(remaining):
            raise ValueError("Unable to sort converted graph")
        remaining = later
    del revised.graph.node[:]
    revised.graph.node.extend(ordered)
    onnx.checker.check_model(revised, full_check=True)
    onnx.save(revised, str(a.out))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    before, after = [ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                     for path in (a.source, a.out)]
    rng = np.random.default_rng(42)
    diffs, flips = [], 0
    info = before.get_inputs()[0]
    for _ in range(6):
        image = rng.uniform(-2, 2, info.shape).astype(np.float32)
        left, right = [s.run(None, {info.name: image})[0] for s in (before, after)]
        assert np.isfinite(right).all()
        diffs.append(float(np.max(np.abs(left - right))))
        flips += int(left.argmax() != right.argmax())
    print(json.dumps(dict(cases=6, decision_differences=flips, max_logit_abs_error=max(diffs),
                          original_bytes=a.source.stat().st_size, adapted_bytes=a.out.stat().st_size,
                          original_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
                          adapted_sha256=hashlib.sha256(a.out.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
