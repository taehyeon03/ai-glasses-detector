"""Export attention from frozen ONNX models and test a one-cell mask with equal-area controls."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw

from camera_glasses.data.source_permissions import assert_source
from hw.nano_runtime import NanoRuntime, sha256


DINO = (
    "/encoder/encoder/layer.11/attention/Softmax_output_0",
    "/encoder/encoder/layer.11/attention_1/Softmax_output_0",
)
DETR = ("/model/model/decoder/layers.5/encoder_attn/Softmax_output_0",)


class CaptureRuntime(NanoRuntime):
    def _feed(self, values):
        self.feed = super()._feed(values)
        return self.feed


def score(logits, detr):
    if detr:
        rows = logits[0].astype(np.float64)
        probs = np.exp(rows - rows.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        query = int(probs[:, :2].max(axis=-1).argmax())
        values = rows[query, :2]
    else:
        query = None
        values = logits[0].astype(np.float64)
    probs = np.exp(values - values.max())
    return float(probs[1] / probs.sum()), query


def display(pixels, attention, valid):
    magnitude = attention[valid]
    lo, hi = magnitude.min(), magnitude.max()
    normalized = np.clip((attention - lo) / max(float(hi - lo), 1e-12), 0, 1)
    normalized[~valid] = 0
    h, w = pixels.shape[1:]
    level = cv2.resize(normalized, (w, h), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(level * 255), cv2.COLORMAP_TURBO)[..., ::-1]
    raw = pixels.transpose(1, 2, 0).astype(np.uint8)
    overlay = cv2.addWeighted(raw, .55, color, .45, 0)
    return Image.fromarray(overlay)


def cell_box(pixels, position, cells):
    y, x = position
    h, w = pixels.shape[1:]
    return x * w // cells, y * h // cells, (x + 1) * w // cells, (y + 1) * h // cells


def occlude(pixels, position, cells):
    x0, y0, x1, y1 = cell_box(pixels, position, cells)
    masked = pixels.copy()
    rgb = pixels.transpose(1, 2, 0).astype(np.uint8)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=(pixels.shape[1] / cells) * .65)
    masked[:, y0:y1, x0:x1] = blurred[y0:y1, x0:x1].transpose(2, 0, 1)
    return masked


def assess(session, logits_name, feed, desc, attention, valid, score0, detr, rng):
    key, index = desc
    pixels = feed[key][index]
    top = np.unravel_index(np.where(valid, attention, -1).argmax(), attention.shape)
    alternatives = [tuple(p) for p in np.argwhere(valid) if tuple(p) != top]
    controls = rng.choice(len(alternatives), size=min(6, len(alternatives)), replace=False)
    confidence = score0 if score0 >= .5 else 1 - score0
    drops = []
    for point in [top, *(alternatives[i] for i in controls)]:
        edited = feed[key].copy()
        edited[index] = occlude(pixels, point, attention.shape[0])
        altered, _ = score(session.run([logits_name], {**feed, key: edited})[0], detr)
        drops.append(confidence - (altered if score0 >= .5 else 1 - altered))
    reference = median(drops[1:])
    return dict(high_drop=drops[0], control_median_drop=reference, excess_drop=drops[0] - reference,
                grid_size=attention.shape[0], cell_yx=[int(value) for value in top],
                mask_box_xyxy=[int(value) for value in cell_box(pixels, top, attention.shape[0])])


def render(bundle, samples, out, name, mark_masks=False):
    runtime = CaptureRuntime(bundle, providers=("cpu",), ort_threads=3, target_policy="largest_face")
    metadata = runtime.metadata
    assert sha256(bundle / "model.onnx") == metadata["model_sha256"]
    detr = metadata["mode"] == "detr-wide-roi"
    model = onnx.load(bundle / "model.onnx")
    logits = model.graph.output[0].name
    tensors = DETR if detr else DINO
    for tensor in tensors:
        model.graph.output.append(onnx.helper.make_tensor_value_info(tensor, onnx.TensorProto.FLOAT, None))
    rng = np.random.default_rng(20261205)
    rows = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "attention.onnx"
        onnx.save(model, path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for sample, rgb in samples:
            prediction = runtime.predict(rgb)
            base = prediction["camera_probability"]
            row = dict(id=sample["id"], domain=sample["domain"], truth=sample["truth"], probability=base, panels={})
            rows.append(row)
            if base is None:
                row["reason"] = prediction["reason"]
                continue
            feed = runtime.feed
            output, *layers = session.run([logits, *tensors], feed)
            rendered, query = score(output, detr)
            row["parity_abs_error"] = abs(rendered - base)
            if row["parity_abs_error"] > 1e-5:
                raise ValueError(f'Adding attention outputs changed scores for {sample["id"]}')
            if detr:
                pixels = feed["global_image"][0]
                mask = feed["pixel_mask"][0].astype(np.uint8)
                valid = cv2.resize(mask.astype(np.float32), (10, 10), interpolation=cv2.INTER_AREA) > .99
                attention = layers[0].reshape(-1, output.shape[1], 100)[:, query].mean(axis=0).reshape(10, 10)
                panels = [("wide", ("global_image", 0), pixels, attention, valid)]
                row["query"] = query
            else:
                global_map = layers[0][0, :, 0, -256:].mean(axis=0).reshape(16, 16)
                panels = [("global", ("global_image", 0), feed["global_image"][0], global_map, np.ones((16,16), bool))]
                for i, part in enumerate(("left", "bridge", "right")):
                    if feed["valid"][0, i] > 0:
                        attention = layers[1][i, :, 0, -64:].mean(axis=0).reshape(8, 8)
                        panels.append((part, ("parts", (0, i)), feed["parts"][0, i], attention, np.ones((8,8), bool)))
            for part, desc, pixels, attention, valid in panels:
                if not valid.any():
                    continue
                target = out / f'{sample["id"]}-{name}-{part}.png'
                image = display(pixels, attention, valid)
                if detr:
                    box = cv2.boundingRect(mask)
                    x, y, w, h = box
                    image = image.crop((x, y, x + w, y + h))
                image.save(target)
                if part != "global" or len(panels) == 1:
                    result = assess(session, logits, feed, desc, attention, valid, base, detr, rng)
                    row["panels"][part] = result
                    if mark_masks:
                        marked = Image.fromarray(pixels.transpose(1, 2, 0).astype(np.uint8))
                        x0, y0, x1, y1 = result["mask_box_xyxy"]
                        draw = ImageDraw.Draw(marked)
                        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffffff", width=3)
                        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#e51e42", width=1)
                        if detr:
                            marked = marked.crop((x, y, x + w, y + h))
                        marked.save(target.with_stem(f"{target.stem}-mask"))
            print(name, sample["id"], flush=True)
    return dict(model_sha256=metadata["model_sha256"], provider="CPUExecutionProvider", rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "dino", "detr", "out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--mark-masks", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    manifest = json.loads(args.samples.read_text())
    samples = []
    for row in manifest["rows"]:
        path = args.samples.parent / row["file"]
        if row.get("source_sha256"):
            permissions = manifest.get("permissions", {}).get(row["domain"])
            use = "research_evaluation" if row["domain"] in {"seedance", "seedance-proxy"} else "region_analysis"
            assert_source(row, permissions, use=use)
        if sha256(path) != row["frame_sha256"]:
            raise ValueError(f"Frame changed: {path.name}")
        samples.append((row, np.asarray(Image.open(path).convert("RGB"))))
    result = {name: render(getattr(args, name), samples, args.out, name, args.mark_masks)
              for name in ("dino", "detr")}
    (args.out / "attention-check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
