"""Write a 224x224 copy of YuNet 2023mar for onnxruntime / TensorRT on the Jetson Nano.

    python scripts/make_yunet_224.py BUNDLE/face_detection_yunet_2023mar.onnx

Writes face_detection_yunet_2023mar_224.onnx next to the input.
With --check IMAGE..., the copy is compared with cv2.FaceDetectorYN (OpenCV >= 4.8) on the PC.
Needs the `onnx` package on the PC only.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_static(source, target, size=224):
    import onnx
    model = onnx.load(str(source))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value = size
    dims[3].dim_value = size
    cells = {8: (size // 8) ** 2, 16: (size // 16) ** 2, 32: (size // 32) ** 2}
    for output in model.graph.output:
        stride = int(output.name.rsplit("_", 1)[1])
        output.type.tensor_type.shape.dim[1].dim_value = cells[stride]
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))
    return target


def check(source, target, images):
    import cv2
    import numpy as np
    from PIL import Image

    from hw.yunet import OrtYuNet
    reference = cv2.FaceDetectorYN.create(str(source), "", (224, 224), 0.6, 0.3, 5000)
    ours = OrtYuNet(target)
    worst = 0.0
    for path in images:
        rgb = np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for threshold in (0.6, 0.3):
            reference.setScoreThreshold(threshold)
            ours.setScoreThreshold(threshold)
            _, a = reference.detect(bgr)
            _, b = ours.detect(bgr)
            if (a is None) != (b is None) or (a is not None and len(a) != len(b)):
                raise SystemExit("{} t={}: face count differs ({} vs {})".format(
                    path, threshold, None if a is None else len(a), None if b is None else len(b)))
            if a is not None:
                error = float(np.abs(a - b).max())
                worst = max(worst, error)
                print("{} t={} faces={} max_abs_diff={:.5f}".format(Path(path).name, threshold, len(a), error))
    print("worst difference:", worst)
    if worst > 0.05:
        raise SystemExit("onnxruntime decoder does not match OpenCV")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("--check", nargs="*", default=[], help="face images for comparing with OpenCV")
    args = parser.parse_args()
    source = Path(args.source)
    target = make_static(source, source.with_name(source.stem + "_224.onnx"))
    print("wrote", target)
    if args.check:
        check(source, target, args.check)


if __name__ == "__main__":
    main()
