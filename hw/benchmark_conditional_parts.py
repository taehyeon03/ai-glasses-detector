"""Time the exact L1 bypass with the Nano's existing CPU runtimes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from hw.camera_part_support import CameraPartRuntime
from hw.nano_runtime import NanoRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "part", "frames", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    base = NanoRuntime(args.base, providers=("cpu",), target_policy="largest_face")
    part = CameraPartRuntime(args.part)
    frames = sorted(args.frames.glob("*.jpg"))
    if not frames:
        raise ValueError("No benchmark images")
    timings = {"always": [], "conditional": []}
    calls = Counter()
    confusion = [[0, 0], [0, 0]]
    differences = 0
    for i, path in enumerate(frames[:5] + frames):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        predictions = {}
        modes = list(timings)
        if i % 2:
            modes.reverse()
        for mode in modes:
            start = perf_counter()
            score = base.predict(image)["camera_probability"]
            call = mode == "always" or (score is not None and .05 <= score < .95)
            value = part.predict(image)["camera_probability"] if call else None
            tau = .05 if value is not None and value >= .014170020818710329 else .95
            predictions[mode] = score is not None and score >= tau
            elapsed = (perf_counter() - start) * 1000
            if i >= min(5, len(frames)):
                calls[mode] += call
                timings[mode].append(elapsed)
        if i >= min(5, len(frames)):
            truth = int(path.name.split("-")[1])
            confusion[truth][int(predictions["conditional"])] += 1
            differences += predictions["always"] != predictions["conditional"]
    report = dict(frames=len(frames), calls=dict(calls), differences=differences,
                  confusion_matrix=confusion, base_sha256=base.info["model_sha256"],
                  part_sha256=part.info["model_sha256"],
                  latency_ms={name: dict(mean=float(np.mean(values)), p50=float(np.median(values)),
                                         p95=float(np.percentile(values, 95)))
                              for name, values in timings.items()})
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if differences:
        raise AssertionError("Conditional decisions changed")


if __name__ == "__main__":
    main()
