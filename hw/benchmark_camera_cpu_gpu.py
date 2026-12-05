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
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--part", action="store_true")
    kind.add_argument("--clip", action="store_true")
    kind.add_argument("--daepil", action="store_true")
    parser.add_argument("--cpu-yoloe", action="store_true",
                        help="Keep YOLOE on CPU while comparing GPU and CPU classifiers")
    parser.add_argument("--gpu-bundle", type=Path,
                        help="Use a separate GPU bundle with the same preprocessing")
    args = parser.parse_args()
    gpu_bundle = args.gpu_bundle or args.bundle
    if args.cpu_yoloe and not (args.clip or args.daepil):
        parser.error("--cpu-yoloe requires a CLIP pipeline")
    cv2.setNumThreads(1)
    print("Building or loading device engine", flush=True)
    if args.part:
        from hw.camera_part_support import CameraPartRuntime
        sessions = {"cpu": CameraPartRuntime(args.bundle), "gpu": CameraPartRuntime(args.bundle)}
        sessions["gpu"].session = TensorRTSession(gpu_bundle / "model.onnx")
        sessions["gpu"].name = sessions["gpu"].session.get_inputs()[0].name
        cpu_detector = gpu_detector = "CPU"
    elif args.clip or args.daepil:
        if args.daepil:
            from hw.daepil_runtime import DaepilRuntime
            runtime, filename = DaepilRuntime, "mobileclip-trained.onnx"
        else:
            from hw.comparison_onnx_runtimes import ClipCropRuntime
            runtime, filename = ClipCropRuntime, "classifier.onnx"
        gpu = runtime(args.bundle, threads=4)
        gpu.classifier = TensorRTSession(gpu_bundle / filename)
        has_detector = gpu.detector is not None
        if has_detector and not args.cpu_yoloe:
            gpu.detector = TensorRTSession(gpu_bundle / "yoloe-26n-seg.onnx")
        sessions = {"gpu": gpu, "cpu": runtime(args.bundle, threads=4)}
        cpu_detector = "CPU" if has_detector else None
        gpu_detector = cpu_detector if args.cpu_yoloe else ("TensorRT8-direct" if has_detector else None)
    else:
        cpu_detector = gpu_detector = "TensorRT8-direct"
        sessions = {"gpu": NanoRuntime(gpu_bundle, direct_trt=True, detector_trt=True, target_policy="largest_face"),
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
            if scores[name] is not None and not np.isfinite(scores[name]):
                raise ValueError("Non-finite {} score on {}".format(name, path.name))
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
                cpu_detector=cpu_detector, gpu_detector=gpu_detector,
                gpu_backend="TensorRT8-direct")
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
