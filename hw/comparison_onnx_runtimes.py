"""Nano runtimes for the comparison models that had only PC runtimes (M0r, M5, M6 and M4).

tools/evaluation/comparison_runtimes.py runs these models with PyTorch on the PC.
The Nano has Python 3.6 and no PyTorch, so these classes use ONNX Runtime, NumPy, PIL and OpenCV only.
predict() returns the same fields as hw/nano_runtime.NanoRuntime.predict.
Both classes are checked against the PC frame logs before their Nano timings are reported.
"""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from hw.yoloe_glasses_crop import detect_glasses


def session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def square_crop(box, size, padding):
    """The same square crop as camera_glasses.training.clip_view_comparison.square_crop."""
    width, height = size
    x0, y0, x1, y1 = box
    side = min(width, height, math.ceil(max(x1 - x0, y1 - y0) * (1 + padding)))
    left = max(0, min(width - side, math.floor((x0 + x1 - side) / 2)))
    top = max(0, min(height - side, math.floor((y0 + y1 - side) / 2)))
    return [left, top, left + side, top + side]


def resize_center_crop(image, size, crop, interpolation):
    width, height = image.size
    if width <= height:
        new = (size, int(size * height / width))
    else:
        new = (int(size * width / height), size)
    image = image.resize(new, Image.BICUBIC if interpolation == 'bicubic' else Image.BILINEAR)
    left, top = int(round((new[0] - crop) / 2.)), int(round((new[1] - crop) / 2.))
    return np.asarray(image.crop((left, top, left + crop, top + crop)), dtype=np.float32) / 255.


class ClipCropRuntime:
    """A bundle written by tools/export/clip_comparison_onnx.py: YOLOE glasses crop, then the CLIP classifier."""

    def __init__(self, bundle, threads=4):
        root = Path(bundle)
        self.config = json.loads((root / 'bundle.json').read_text())
        self.classifier = session(root / 'classifier.onnx', threads)
        self.detector = session(root / 'yoloe-26n-seg.onnx', threads) if self.config['view'] == 'yoloe_crop' else None
        p = self.config['preprocess']
        self.mean = None if p['mean'] is None else np.array(p['mean'], np.float32)
        self.std = None if p['std'] is None else np.array(p['std'], np.float32)
        self.info = dict(bundle=str(root), encoder=self.config['encoder'], view=self.config['view'],
                         model_sha256=self.config['classifier_sha256'], classifier_sha256=self.config['classifier_sha256'], detector_sha256=self.config['detector_sha256'],
                         providers_used=['CPUExecutionProvider'], threads=threads)

    def close(self):
        self.classifier = self.detector = None

    def predict(self, rgb):
        start = perf_counter()
        image = Image.fromarray(rgb)
        box, reason, detected = None, 'scored', None
        if self.detector is not None:
            box, _ = detect_glasses(self.detector, rgb, self.config['detector_threshold'])
            detected = perf_counter()
            if box is not None:
                image = image.crop(tuple(square_crop(box, image.size, self.config['crop_padding'])))
            else:
                reason = 'full_frame_fallback'
        p = self.config['preprocess']
        array = resize_center_crop(image, p['size'], p['crop'], p['interpolation'])
        if self.mean is not None:
            array = (array - self.mean) / self.std
        blob = np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=np.float32)
        ready = perf_counter()
        logits = self.classifier.run(None, {'pixels': blob})[0][0]
        scores = np.exp(logits - logits.max())
        done = perf_counter()
        return dict(camera_probability=float(scores[1] / scores.sum()), reason=reason, estimated_glasses_box=box,
                    detector_ms=None if detected is None else (detected - start) * 1000,
                    inference_ms=(done - ready) * 1000, pipeline_ms=(done - start) * 1000)


class SingleStageYoloRuntime:
    """M4: one YOLO11n ONNX model; the score comes from its most confident anchor, as in single_stage_yolo.image_score."""

    def __init__(self, bundle, threads=4, engine_sha256=None, require_box=False):
        root = Path(bundle)
        model = root / 'model.onnx'
        self.size = json.loads((root / 'config.json').read_text())['image_size']
        self.require_box = require_box
        import hashlib
        if engine_sha256 is not None:
            from hw.tensorrt_session import TensorRTSession
            self.session = TensorRTSession(model, engine_sha256=engine_sha256)
        else:
            self.session = session(model, threads)
        self.info = dict(bundle=str(root), model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                         providers_used=self.session.get_providers(), threads=threads)
        if engine_sha256 is not None:
            self.info['engine_sha256'] = engine_sha256

    def close(self):
        close_session = getattr(self.session, 'close', None)
        if close_session is not None:
            close_session()
        self.session = None

    def predict(self, rgb):
        import cv2
        start = perf_counter()
        height, width = rgb.shape[:2]
        scale = min(self.size / width, self.size / height)
        w, h = round(width * scale), round(height * scale)
        left, top = round((self.size - w) / 2 - .1), round((self.size - h) / 2 - .1)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top+h, left:left+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        ready = perf_counter()
        output = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0]
        classes = output[4:6]
        best = int(classes.max(0).argmax())
        ordinary, camera = float(classes[0, best]), float(classes[1, best])
        confidence = max(camera, ordinary)
        score = camera / max(camera + ordinary, 1e-9)
        reason = 'scored' if confidence >= .25 else 'low_confidence_box'
        result = dict(camera_probability=score, reason=reason, detector_confidence=confidence)
        if self.require_box:
            # Undo the letterbox on the same anchor that supplied the class score.
            box = None
            if confidence >= .25:
                cx, cy, bw, bh = map(float, output[:4, best])
                if all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                    x0 = max(0., (cx - bw / 2 - left) / scale)
                    y0 = max(0., (cy - bh / 2 - top) / scale)
                    x1 = min(width, (cx + bw / 2 - left) / scale)
                    y1 = min(height, (cy + bh / 2 - top) / scale)
                    if x1 > x0 and y1 > y0:
                        box = [x0, y0, x1, y1]
                if box is None:
                    result['reason'] = 'invalid_glasses_box'
            result['estimated_glasses_box'] = box
            if box is None:
                result['camera_probability'] = None
        done = perf_counter()
        result.update(detector_ms=None, inference_ms=(done - ready) * 1000,
                      pipeline_ms=(done - start) * 1000)
        return result
