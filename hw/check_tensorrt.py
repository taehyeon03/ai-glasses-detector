"""Check both Nano engines against ONNX Runtime before enabling the GPU path."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from hw.tensorrt_session import TensorRTSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    results = {}
    rng = np.random.RandomState(42)
    for name in ('model.onnx', 'face_detection_yunet_2023mar_224.onnx'):
        path = Path(args.bundle) / name
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        cpu = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        gpu = TensorRTSession(path)
        names = [item.name for item in cpu.get_outputs()]
        worst_abs, worst_scaled, worst_probability = 0., 0., 0.
        for case in range(5):
            feed = {item.name: rng.uniform(0, 255, item.shape).astype(np.float32) for item in cpu.get_inputs()}
            for item in cpu.get_inputs():
                if item.type == 'tensor(int64)':
                    feed[item.name] = np.ones(item.shape, dtype=np.int64)
                elif item.type == 'tensor(uint8)':
                    feed[item.name] = feed[item.name].astype(np.uint8)
            if 'valid' in feed:
                feed['valid'] = np.asarray([[1,1,1],[0,0,0],[1,0,0],[0,1,0],[0,0,1]][case],np.float32)[None]
            reference, actual = cpu.run(names, feed), gpu.run(names, feed)
            for a, b in zip(reference, actual):
                if not np.all(np.isfinite(b)):
                    raise RuntimeError('Nonfinite TensorRT output')
                delta = float(np.abs(a-b).max())
                worst_abs = max(worst_abs, delta)
                worst_scaled = max(worst_scaled, delta / max(1., float(np.abs(a).max())))
            if name == 'model.onnx':
                def probability(x):
                    x = np.exp(x-x.max(axis=-1, keepdims=True))
                    return x / x.sum(axis=-1, keepdims=True)
                worst_probability = max(worst_probability, float(np.abs(probability(reference[0])-probability(actual[0])).max()))
        results[name] = dict(max_abs_error=worst_abs, max_scaled_error=worst_scaled,
                             max_probability_error=worst_probability, random_inputs=5)
        gpu.close()
        if worst_scaled > .03 or worst_probability > .01:
            raise RuntimeError('GPU parity tolerance exceeded: '+str(results))
    Path(args.out).write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
