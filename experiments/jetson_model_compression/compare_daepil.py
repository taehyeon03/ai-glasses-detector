"""Compare the verified Daepil pipeline with and without the unused mask outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2

from hw.daepil_runtime import DaepilRuntime
from hw.nano_runtime import sha256, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("stripped", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("registry", type=Path)
    args = parser.parse_args()
    record = json.loads(args.reference.read_text())
    if not any(row.get("source_sha256") == record["source_sha256"] and row.get("approved") is True
               and "research_evaluation" in row.get("allowed_uses", [])
               for row in json.loads(args.registry.read_text())["records"]):
        raise ValueError("Reference has no permission record")
    path = args.reference.with_name("reference.png")
    if sha256(path) != record["file_sha256"]:
        raise ValueError("Reference file hash mismatch")
    frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    if hashlib.sha256(frame.tobytes()).hexdigest() != record["rgb_sha256"]:
        raise ValueError("Reference RGB hash mismatch")
    measurements = []
    for bundle in (args.original, args.stripped):
        runtime = DaepilRuntime(bundle)
        for _ in range(2):
            runtime.predict(frame)
        start = perf_counter()
        rows = [runtime.predict(frame) for _ in range(12)]
        elapsed = perf_counter() - start
        runtime.close()
        measurements.append(dict(
            bundle=bundle.name, info=runtime.info, runs=len(rows),
            pipeline_ms=summarize([row["pipeline_ms"] for row in rows]),
            detector_ms=summarize([row["detector_ms"] for row in rows]),
            throughput_fps=len(rows) / elapsed,
            rows=rows,
        ))
    print(json.dumps(dict(reference_rgb_sha256=record["rgb_sha256"], measurements=measurements)))


if __name__ == "__main__":
    main()
