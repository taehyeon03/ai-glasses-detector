"""Compare the CPU and GPU A1 + conditional L1 decision on stored frames."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from hw.camera_part_support import CameraPartRuntime
from hw.nano_runtime import NanoRuntime
from hw.tensorrt_session import TensorRTSession


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "part", "frames", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    gpu_part = CameraPartRuntime(a.part)
    gpu_part.session = TensorRTSession(a.part / "model.onnx")
    gpu_part.name = gpu_part.session.get_inputs()[0].name
    models = {
        "cpu": (NanoRuntime(a.base, providers=("cpu",), detector_trt=True, target_policy="largest_face"),
                CameraPartRuntime(a.part)),
        "gpu": (NanoRuntime(a.base, direct_trt=True, detector_trt=True, target_policy="largest_face"),
                gpu_part),
    }
    frames = sorted(a.frames.glob("*.jpg"))
    assert len(frames) >= 5
    ms = {backend: [] for backend in models}
    matrix = {backend: [[0, 0], [0, 0]] for backend in models}
    calls, changed, call_changes = Counter(), 0, 0
    for i, path in enumerate(frames[:5] + frames):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        decisions, called = {}, {}
        for backend in (("gpu", "cpu") if i % 2 else ("cpu", "gpu")):
            base, part = models[backend]
            t = perf_counter()
            score = base.predict(image)["camera_probability"]
            if score is not None and not np.isfinite(score):
                raise ValueError("Non-finite base score")
            called[backend] = score is not None and .05 <= score < .95
            evidence = part.predict(image)["camera_probability"] if called[backend] else None
            if evidence is not None and not np.isfinite(evidence):
                raise ValueError("Non-finite part score")
            tau = .05 if evidence is not None and evidence >= .014170020818710329 else .95
            decisions[backend] = score is not None and score >= tau
            elapsed = (perf_counter() - t) * 1000
            if i >= 5:
                ms[backend].append(elapsed)
                calls[backend] += called[backend]
                matrix[backend][int(path.name.split("-")[1])][int(decisions[backend])] += 1
        if i >= 5:
            changed += decisions["cpu"] != decisions["gpu"]
            call_changes += called["cpu"] != called["gpu"]
    report = dict(frames=len(frames), calls=dict(calls), decisions_changed=changed,
                  calls_changed=call_changes, confusion_matrices=matrix,
                  latency_ms={backend: dict(p50=float(np.median(v)), p95=float(np.percentile(v, 95)),
                                            mean=float(np.mean(v))) for backend, v in ms.items()},
                  base_face_detector="TensorRT8-direct for both", l1_face_detector="CPU for both")
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
