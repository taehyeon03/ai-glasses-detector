import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from hw.nano_runtime import NanoRuntime
from hw.tensorrt_session import TensorRTSession


def latency(values):
    return dict(mean=float(np.mean(values)), p50=float(np.median(values)),
                p95=float(np.percentile(values, 95)), n=len(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print("Building or loading device engine", flush=True)
    if args.part:
        from hw.camera_part_support import CameraPartRuntime
        sessions = {"cpu": CameraPartRuntime(args.bundle), "gpu": CameraPartRuntime(args.bundle)}
        sessions["gpu"].session = TensorRTSession(args.bundle / "model.onnx")
        sessions["gpu"].name = sessions["gpu"].session.get_inputs()[0].name
    else:
        sessions = {"gpu": NanoRuntime(args.bundle, direct_trt=True, detector_trt=True, target_policy="largest_face"),
                    "cpu": NanoRuntime(args.bundle, providers=("cpu",), detector_trt=True, target_policy="largest_face")}
    print("Running matched frames", flush=True)
    paths = sorted(args.frames.glob("*.jpg"))
    assert paths
    metrics = {name: {"pipeline": [], "inference": []} for name in sessions}
    diffs, coverage_diff = [], 0
    thresholds = (.014170020818710329,) if args.part else (.4, .5)
    changed = {str(tau): 0 for tau in thresholds}
    for i, path in enumerate(paths[:5] + paths):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        scores = {}
        for name in (("cpu", "gpu") if i % 2 else ("gpu", "cpu")):
            start = perf_counter()
            result = sessions[name].predict(image)
            total = (perf_counter() - start) * 1000
            scores[name] = result["camera_probability"]
            if i >= 5:
                metrics[name]["pipeline"].append(total)
                if result.get("inference_ms") is not None:
                    metrics[name]["inference"].append(result["inference_ms"])
        if i >= 5:
            a, b = scores["cpu"], scores["gpu"]
            coverage_diff += int((a is None) != (b is None))
            if a is not None and b is not None:
                diffs.append(abs(a-b))
            for tau in thresholds:
                changed[str(tau)] += int((a is not None and a >= tau) != (b is not None and b >= tau))
    data = dict(frames=len(paths), coverage_differences=coverage_diff, decision_differences=changed,
                score_diff=dict(n=len(diffs), max=max(diffs) if diffs else None,
                                mean=float(np.mean(diffs)) if diffs else None),
                latency_ms={name: {key: latency(v) for key, v in group.items() if v}
                            for name, group in metrics.items()},
                model_inputs="same saved benchmark frames",
                cpu_detector="CPU" if args.part else "TensorRT8-direct",
                gpu_detector="CPU" if args.part else "TensorRT8-direct",
                gpu_backend="TensorRT8-direct")
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
