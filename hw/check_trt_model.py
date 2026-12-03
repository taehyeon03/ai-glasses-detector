"""Record parser compatibility without claiming an engine or speed result."""
import argparse
import hashlib
import json
from pathlib import Path

import tensorrt as trt

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True)
    parser.add_argument('--out',required=True)
    args = parser.parse_args()
    root = Path(args.bundle)
    manifest = json.loads((root/'manifest.json').read_text())
    if hashlib.sha256((root/'model.onnx').read_bytes()).hexdigest() != manifest['model_sha256']:
        raise ValueError('Model hash mismatch')
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    reader = trt.OnnxParser(network,logger)
    passed = reader.parse((root/'model.onnx').read_bytes())
    result = dict(parsed=passed,model_sha256=manifest['model_sha256'],
                  source_checkpoint_sha256=manifest.get('source_checkpoint_sha256'),tensorrt=trt.__version__,
                  errors=[str(reader.get_error(i)) for i in range(reader.num_errors)],engine_built=False,
                  measurement='parser only; no claim of inference compatibility or speed')
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
