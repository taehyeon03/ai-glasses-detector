"""Keep only box coordinates and scores in the single-class YOLOE export."""
import argparse
from pathlib import Path
import tempfile

import onnx
from onnx import utils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.source)
    graph = model.graph
    output, masks = graph.output
    shape = tuple(dim.dim_value for dim in output.type.tensor_type.shape.dim)
    concat = next(node for node in graph.node if output.name in node.output)
    if shape != (1, 37, 8400) or concat.op_type != "Concat" or len(concat.input) != 3:
        parser.error("Expected the verified single-class YOLOE-26n-seg layout")
    del concat.input[2]
    output.type.tensor_type.shape.dim[1].dim_value = 5
    graph.output.remove(masks)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "boxes.onnx"
        onnx.save(model, path)
        utils.extract_model(str(path), str(args.target), [graph.input[0].name], [output.name])
    print("{} -> {} bytes".format(args.source.stat().st_size, args.target.stat().st_size))


if __name__ == "__main__":
    main()
