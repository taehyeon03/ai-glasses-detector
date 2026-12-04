"""Count the parameters of the ONNX files that each Nano pipeline loads.

The count is the number of elements in the floating-point initializers of each graph.
Folded constants (for example the CLIP prompt embeddings) are counted too, so the number is an upper bound.
Usage: python -m tools.reporting.onnx_parameters --model NAME=FILE[,FILE...] ... --out FILE.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def count(path):
    import onnx
    graph = onnx.load(str(path), load_external_data=False).graph
    floats = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16}
    return int(sum(int(np.prod(t.dims)) for t in graph.initializer if t.data_type in floats))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = {}
    for spec in args.model:
        name, files = spec.split('=', 1)
        parts = {Path(f).name: dict(parameters=count(f), bytes=Path(f).stat().st_size) for f in files.split(',')}
        result[name] = dict(parts=parts, parameters=sum(p['parameters'] for p in parts.values()),
                            bytes=sum(p['bytes'] for p in parts.values()))
        print(name, f"{result[name]['parameters'] / 1e6:.2f}M", {k: f"{v['parameters'] / 1e6:.2f}M" for k, v in parts.items()})
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
