"""Measure the initial and distilled MobileNet bundles on the Nano."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from hw.nano_runtime import NanoRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundles", "frames", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    runtimes = {name: NanoRuntime(args.bundles / name, providers=("cpu",), target_policy="largest_face")
                for name in ("initial", "distilled")}
    frames = sorted(args.frames.glob("*.jpg"))
    if not frames:
        raise ValueError("No benchmark images")
    report = {name: dict(info=runtime.info, timings=[], inference=[])
              for name, runtime in runtimes.items()}
    for i, path in enumerate(frames[:5] + frames):
        frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        names = list(runtimes)
        if i % 2:
            names.reverse()
        for name in names:
            start = perf_counter()
            result = runtimes[name].predict(frame)
            elapsed = (perf_counter() - start) * 1000
            if i >= min(5, len(frames)):
                report[name]["timings"].append(elapsed)
                if result.get("inference_ms") is not None:
                    report[name]["inference"].append(result["inference_ms"])
    for row in report.values():
        for key in ("timings", "inference"):
            values = row[key]
            row[key] = dict(count=len(values), p50=float(np.median(values)), mean=float(np.mean(values)),
                            p95=float(np.percentile(values, 95)))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
