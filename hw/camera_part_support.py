"""Light camera-part detector (L1) on the Jetson Nano, alone or as a support of a base model.

The PC runtime is camera_glasses.inference.camera_parts.CameraPartYoloRuntime. The Nano has Python 3.6,
OpenCV 4.1 and no PyTorch, so this file repeats the same steps with ONNX Runtime, NumPy and OpenCV only:
  1. YuNet on a 224 letterbox (black canvas, INTER_AREA), score threshold 0.6 then 0.3, largest face.
  2. pipeline.image_views.geometry gives the glasses ROI; it is mapped back to original pixels.
  3. The glasses crop pads the ROI by 0.3 of its width and 0.6 of its height (part_crop_window).
  4. The crop is letterboxed to the L1 input size (grey 114 canvas, INTER_LINEAR) and scored by YOLO11n.
The image score is the highest camera_part confidence. The Nano scores are compared with the PC frame
logs before the timings are reported.

PartSupportRuntime runs a base runtime and then L1 on the same frame, one after the other.
Its pipeline time is the sum of both. The decision rules are applied afterwards from the stored scores.
A YuNet result is not shared with the base model, even when the base model also runs YuNet (M1, A1).
"""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from hw.yunet import OrtYuNet
from pipeline.image_views import geometry

YUNET_224 = 'face_detection_yunet_2023mar_224.onnx'


def letterbox_224(rgb, size=224):
    """The same letterbox as camera_glasses.inference.camera_parts.letterbox."""
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, left, top


def letterbox_blob(rgb, size):
    """The same input as camera_glasses.training.single_stage_yolo.letterbox_blob."""
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    w, h = round(width * scale), round(height * scale)
    left, top = round((size - w) / 2 - .1), round((size - h) / 2 - .1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + h, left:left + w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.


def part_crop_window(roi, size, pad_x=.3, pad_y=.6):
    x0, y0, x1, y1 = roi
    w, h = x1 - x0, y1 - y0
    return [int(max(0, x0 - pad_x * w)), int(max(0, y0 - pad_y * h)), int(min(size[0], x1 + pad_x * w)), int(min(size[1], y1 + pad_y * h))]


class CameraPartRuntime:
    """Bundle: model.onnx, config.json (image_size) and face_detection_yunet_2023mar_224.onnx."""

    def __init__(self, bundle, threads=4):
        import hashlib
        import onnxruntime as ort
        root = Path(bundle)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / 'model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        self.name = self.session.get_inputs()[0].name
        self.size = json.loads((root / 'config.json').read_text())['image_size']
        self.detector = OrtYuNet(root / YUNET_224, (224, 224), .6, .3, 5000)
        self.info = dict(bundle=str(root), model_sha256=hashlib.sha256((root / 'model.onnx').read_bytes()).hexdigest(),
                         yunet_sha256=hashlib.sha256((root / YUNET_224).read_bytes()).hexdigest(),
                         providers_used=self.session.get_providers(), threads=threads, image_size=self.size,
                         onnxruntime=ort.__version__, opencv=cv2.__version__)

    def close(self):
        self.session = None

    def predict(self, rgb):
        start = perf_counter()
        small, s, left, top = letterbox_224(rgb)
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        self.detector.setScoreThreshold(.6)
        _, faces = self.detector.detect(bgr)
        if faces is None:
            self.detector.setScoreThreshold(.3)
            _, faces = self.detector.detect(bgr)
        info = None
        if faces is not None and len(faces):
            info = geometry(max(faces, key=lambda f: f[2] * f[3]), 224)
        detected = perf_counter()
        if info is None:
            return dict(camera_probability=None, reason='no_face', detector_ms=(detected - start) * 1000,
                        pipeline_ms=(detected - start) * 1000)
        r = info['roi']
        roi = [(r[0] - left) / s, (r[1] - top) / s, (r[2] - left) / s, (r[3] - top) / s]
        x0, y0, x1, y1 = part_crop_window(roi, (rgb.shape[1], rgb.shape[0]))
        blob = letterbox_blob(rgb[y0:y1, x0:x1], self.size)
        ready = perf_counter()
        output = self.session.run(None, {self.name: blob})[0][0]
        done = perf_counter()
        return dict(camera_probability=float(output[4].max()), reason='scored', detector_ms=(detected - start) * 1000,
                    preprocessing_ms=(ready - detected) * 1000, inference_ms=(done - ready) * 1000, pipeline_ms=(done - start) * 1000)


class PartSupportRuntime:
    """Base runtime, then L1. camera_probability stays the base score; part_score carries the L1 score."""

    def __init__(self, base, part):
        self.base, self.part = base, part
        self.info = dict(base=getattr(base, 'info', {}), part=part.info,
                         timing='base pipeline + L1 pipeline, sequential, no shared YuNet result')

    def close(self):
        self.base.close()
        self.part.close()

    def predict(self, rgb):
        start = perf_counter()
        b = self.base.predict(rgb)
        middle = perf_counter()
        p = self.part.predict(rgb)
        done = perf_counter()
        return dict(camera_probability=b.get('camera_probability'), reason=b.get('reason'), part_score=p.get('camera_probability'),
                    part_reason=p.get('reason'), detector_ms=b.get('detector_ms'), inference_ms=b.get('inference_ms'),
                    base_ms=(middle - start) * 1000, part_ms=(done - middle) * 1000, pipeline_ms=(done - start) * 1000)
