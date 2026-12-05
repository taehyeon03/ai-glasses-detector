"""Check one ONNX graph with the Nano's TensorRT parser."""
import hashlib
import json
from pathlib import Path
import sys

import tensorrt as trt

def main():
    path = Path(sys.argv[1])
    payload = path.read_bytes()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    accepted = parser.parse(payload)
    record = dict(parsed=bool(accepted), sha256=hashlib.sha256(payload).hexdigest(),
                  tensorrt=trt.__version__, errors=[str(parser.get_error(i)) for i in range(parser.num_errors)],
                  inputs=[dict(name=network.get_input(i).name, shape=list(network.get_input(i).shape),
                               dtype=str(network.get_input(i).dtype)) for i in range(network.num_inputs)])
    Path(sys.argv[2]).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
