"""Measure one YOLO engine against ONNX Runtime on identical saved frames."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort


def blob_for(image, size):
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    w, h = round(width * scale), round(height * scale)
    x, y = round((size - w) / 2 - .1), round((size - h) / 2 - .1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.


def summarize(values):
    return dict(count=len(values), p50=float(np.median(values)), p95=float(np.percentile(values, 95)),
                mean=float(np.mean(values)))


def decision(output, threshold, part_gate):
    classes = output[4:6]
    best = int(classes.max(0).argmax())
    score = float(classes[1, best] / max(float(classes[:, best].sum()), 1e-9))
    if part_gate:
        cx, cy, w, h = output[:4, best]
        x, y, pw, ph = output[:4]
        inside = (np.abs(x-cx) + pw/2 <= w/2) & (np.abs(y-cy) + ph/2 <= h/2)
        part_score = float(output[6, inside].max()) if inside.any() else 0.
        if part_score < .1:
            score = 0.
    return score >= threshold, score, output[:4, best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("onnx", "frames", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--part-gate", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    cpu = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
    fingerprint = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
    sessions = {"cpu": cpu}
    engine_info = {}
    if args.engine:
        from hw.tensorrt_session import TensorRTSession
        cached = args.onnx.with_name(args.onnx.stem + "." + fingerprint[:16] + ".trt8-fp16.engine")
        if not cached.exists():
            shutil.copyfile(str(args.engine), str(cached))
        gpu = TensorRTSession(args.onnx)
        sessions["fp16"] = gpu
        engine_info = dict(engine_sha256=hashlib.sha256(args.engine.read_bytes()).hexdigest(),
                           engine_bytes=args.engine.stat().st_size, tensorrt=gpu.trt.__version__)
    paths = sorted(args.frames.glob("*.jpg"))
    if not paths:
        raise ValueError("No benchmark frames")
    images = [cv2.imread(str(path)) for path in paths]
    latency = {name: {"pipeline": [], "inference": []} for name in sessions}
    parity = {}
    if args.engine:
        parity = {str(tau): {"decision_differences": 0, "score_absolute_error": [],
                             "top_box_max_coordinate_error_px": []} for tau in (.2, .5)}

    for i, img in enumerate(images[:5] + images):
        predictions = {}
        for name, session in sessions.items():
            start = perf_counter()
            blob = blob_for(img, args.size)
            ready = perf_counter()
            result = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
            predictions[name] = {tau: decision(result, tau, args.part_gate) for tau in (.2, .5)}
            end = perf_counter()
            if i >= min(5, len(images)):
                latency[name]["pipeline"].append((end - start) * 1000)
                latency[name]["inference"].append((end - ready) * 1000)
        if i < min(5, len(images)) or not args.engine:
            continue
        for tau in (.2, .5):
            cp, cs, cb = predictions["cpu"][tau]
            gp, gs, gb = predictions["fp16"][tau]
            result = parity[str(tau)]
            result["decision_differences"] += int(cp != gp)
            result["score_absolute_error"].append(abs(cs - gs))
            result["top_box_max_coordinate_error_px"].append(float(np.max(np.abs(cb - gb))))

    report = dict(model_sha256=fingerprint, onnx_bytes=args.onnx.stat().st_size,
                  onnxruntime=ort.__version__, threshold_part=.1 if args.part_gate else None,
                  shape=args.size, sources=dict((prefix, sum(p.name.startswith(prefix + "-") for p in paths))
                                                for prefix in ("synthetic", "direct", "nano", "seedance")),
                  latency_ms={name: {key: summarize(values) for key, values in row.items()}
                              for name, row in latency.items()}, parity=parity, **engine_info)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
