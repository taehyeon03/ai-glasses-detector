"""Check compression on approved frames and render exact ONNX attention outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw

from camera_glasses.data.source_permissions import assert_dataset
from hw.nano_runtime import NanoRuntime, sha256
from pipeline.image_views import PARTS

ATTENTION = {
    "dino-max": (
        "/encoder/encoder/layer.11/attention/Softmax_output_0",
        "/encoder/encoder/layer.11/attention_1/Softmax_output_0",
    ),
    "detr-wide-roi": ("/model/model/decoder/layers.5/encoder_attn/Softmax_output_0",),
}


def read_frames(path):
    data = json.loads(path.read_text())
    assert_dataset(data)
    windows = {row["inspection_id"]: row["label"] for row in data["windows"]}
    for row in data["frames"]:
        image_path = path.parent / row["path"]
        if sha256(image_path) != row["file_sha256"]:
            raise ValueError("Approved frame file changed")
        rgb = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        if hashlib.sha256(rgb.tobytes()).hexdigest() != row["rgb_sha256"]:
            raise ValueError("Approved frame pixels changed")
        yield row["frame_id"], windows[row["inspection_id"]], rgb


class CaptureRuntime(NanoRuntime):
    def _feed(self, values):
        self.last_feed = super()._feed(values)
        return self.last_feed


def panel(canvas, column, pixels, attention, name):
    lo, hi = attention.min(), attention.max()
    scaled = (255 * (attention - lo) / max(float(hi - lo), 1e-12)).astype(np.uint8)
    high = np.array(Image.fromarray(scaled).resize((224, 224), Image.Resampling.BILINEAR))
    heat = cv2.cvtColor(cv2.applyColorMap(high, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    rgb = Image.fromarray(pixels.transpose(1, 2, 0).astype(np.uint8)).resize((224, 224))
    tile = Image.blend(rgb, Image.fromarray(heat), 0.45)
    canvas.paste(tile, (column * 224, 0))
    ImageDraw.Draw(canvas).text((column * 224 + 5, 231), name, fill="black")


def render_attention(runtime, samples, output):
    mode = runtime.metadata["mode"]
    names = ATTENTION[mode]
    model = onnx.load(runtime.root / "model.onnx")
    for name in names:
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "attention.onnx"
        onnx.save(model, path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        for label, (frame_id, feed) in samples.items():
            canvas = Image.new("RGB", (896 if mode == "dino-max" else 224, 251), "white")
            logits, *layers = session.run(None, feed)
            if mode == "dino-max":
                global_attn, local_attn = layers
                panel(canvas, 0, feed["global_image"][0],
                      global_attn[0, :, 0, -256:].mean(axis=0).reshape(16, 16), "Global CLS (fallback)")
                for index, name in enumerate(PARTS):
                    panel(canvas, index + 1, feed["parts"][0, index],
                          local_attn[index, :, 0, -64:].mean(axis=0).reshape(8, 8), name)
            else:
                probabilities = np.exp(logits[0] - logits[0].max(axis=-1, keepdims=True))
                probabilities /= probabilities.sum(axis=-1, keepdims=True)
                query = int(probabilities[:, :2].max(axis=-1).argmax())
                layer = layers[-1]
                attention = layer.reshape(-1, logits.shape[1], 100)[:, query].mean(axis=0)
                panel(canvas, 0, feed["global_image"][0], attention.reshape(10, 10), "Decoder query {}".format(query))
            canvas.save(output / "{}-{}-{}.png".format(mode, label, frame_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("quantized", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original = CaptureRuntime(args.original, providers=("cpu",), target_policy="largest_face")
    candidate = NanoRuntime(args.quantized, providers=("cpu",), target_policy="largest_face")
    scores = {key: [] for key in ("original", "quantized")}
    errors = []
    samples = {}
    per_frame = []
    for frame_id, label, rgb in read_frames(args.dataset):
        baseline = original.predict(rgb)["camera_probability"]
        quantized = candidate.predict(rgb)["camera_probability"]
        row = dict(frame_id=frame_id, label=label, original=baseline, quantized=quantized)
        per_frame.append(row)
        for key in scores:
            if row[key] is not None:
                scores[key].append((label, row[key] >= .5))
        if baseline is None or quantized is None:
            continue
        errors.append(abs(baseline - quantized))
        if label not in samples:
            samples[label] = (frame_id, original.last_feed)
    if not errors:
        raise ValueError("No frames scored in both variants")
    confusion = {key: [[sum((label == "camera_glasses") == actual and pred == predicted
                             for label, pred in values) for predicted in (False, True)]
                      for actual in (False, True)] for key, values in scores.items()}
    stats = dict(frames=len(per_frame), scored={key: len(values) for key, values in scores.items()},
                 confusion=confusion, mean_probability_error=float(np.mean(errors)),
                 max_probability_error=float(np.max(errors)),
                 class_changes=sum((row["original"] >= .5) != (row["quantized"] >= .5)
                                   for row in per_frame if row["original"] is not None and row["quantized"] is not None))
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    (args.out / "per-frame.json").write_text(json.dumps(per_frame, indent=2) + "\n")
    render_attention(original, samples, args.out)


if __name__ == "__main__":
    main()
