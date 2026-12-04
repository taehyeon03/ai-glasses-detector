"""Crop the existing models' inputs from a YOLOE glasses box instead of YuNet face landmarks.

Why: YuNet must find a face and five landmarks before any model sees the glasses. On the 11
validation clips it missed 29 of 165 frames, and the models then gave no score. 대필's model
detects the glasses directly with YOLOE-26n-seg and rarely lacks a crop. This module lets the
DINO, DETR and MobileNet bundles use the same YOLOE box, so the detector is the only change.

The models were trained on landmark-based regions. To keep their inputs comparable, the YOLOE
box is converted to two synthetic eye points with ratios that are fitted on the training split
(tools/evaluation/calibrate_yoloe_eyes.py). The existing geometry code then builds the same ROI
and part regions as before. The synthetic points are estimates, not detected landmarks.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from hw.nano_runtime import NanoRuntime


def detect_glasses(session, rgb, threshold=.15):
    """Return the best YOLOE glasses box in original pixels and its confidence, as in hw/daepil_runtime.py."""
    height, width = rgb.shape[:2]
    scale = min(640 / width, 640 / height)
    w, h = round(width * scale), round(height * scale)
    left, top = round((640 - w) / 2 - .1), round((640 - h) / 2 - .1)
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top+h, left:left+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
    output = session.get_outputs()[0].name
    proposals = session.run([output], {session.get_inputs()[0].name: blob})[0][0]
    best = int(proposals[4].argmax())
    confidence = float(proposals[4, best])
    if confidence < threshold:
        return None, confidence
    cx, cy, bw, bh = map(float, proposals[:4, best])
    x0, x1 = np.clip([(cx-bw/2-left)/scale, (cx+bw/2-left)/scale], 0, width)
    y0, y1 = np.clip([(cy-bh/2-top)/scale, (cy+bh/2-top)/scale], 0, height)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None, confidence
    return [float(x0), float(y0), float(x1), float(y1)], confidence


def synthetic_eyes(box, calibration):
    """Estimate eye centers from a glasses box with ratios fitted on the training split."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    distance = calibration['distance_per_box_width'] * bw
    cx = (x0 + x1) / 2 + calibration['eye_center_x_offset_per_box_width'] * bw
    cy = (y0 + y1) / 2 + calibration['eye_center_y_offset_per_box_height'] * bh
    return np.array([[cx - distance / 2, cy], [cx + distance / 2, cy]]), distance


class YoloeDetectorShim:
    """Replace the YuNet detector with the interface that NanoRuntime.predict expects."""

    def __init__(self, session, calibration, detector_size):
        self.session, self.calibration, self.size = session, calibration, detector_size
        self.frame = None
        self.last = None

    def setScoreThreshold(self, value):
        return None

    def detect(self, small_bgr):
        # NanoRuntime retries a miss with a lower YuNet threshold; YOLOE runs once per frame.
        if self.last is None:
            box, confidence = detect_glasses(self.session, self.frame)
            self.last = dict(box=box, confidence=confidence)
        box, confidence = self.last['box'], self.last['confidence']
        if box is None:
            return 1, None
        height, width = self.frame.shape[:2]
        # The same letterbox as pipeline.aspect_ratio.letterbox maps original pixels to detector space.
        scale = min(self.size / width, self.size / height)
        sx, sy = max(1, min(self.size, round(width*scale))) / width, max(1, min(self.size, round(height*scale))) / height
        tx, ty = (self.size - round(width*sx)) // 2, (self.size - round(height*sy)) // 2
        eyes, distance = synthetic_eyes(box, self.calibration)
        eyes = eyes * [sx, sy] + [tx, ty]
        distance = distance * sx
        center = eyes.mean(0)
        nose = center + [0, .55 * distance]
        mouth = [center + [-.4 * distance, 1.1 * distance], center + [.4 * distance, 1.1 * distance]]
        face_box = [center[0] - distance, center[1] - .8 * distance, 2 * distance, 2.4 * distance]
        face = np.array([*face_box, *eyes[0], *eyes[1], *nose, *mouth[0], *mouth[1], confidence], dtype=np.float32)
        return 1, face[None]


class YoloeCropRuntime(NanoRuntime):
    """Run an existing bundle with the YOLOE glasses box in place of YuNet landmarks."""

    def __init__(self, bundle, yoloe_path, calibration_path, yoloe_threads=2, **kwargs):
        import onnxruntime as ort
        super().__init__(bundle, **kwargs)
        options = ort.SessionOptions()
        options.intra_op_num_threads = yoloe_threads
        session = ort.InferenceSession(str(yoloe_path), sess_options=options, providers=['CPUExecutionProvider'])
        calibration = json.loads(Path(calibration_path).read_text())
        self.detector = YoloeDetectorShim(session, calibration, self.detector_size)
        self.detector_backend = 'YOLOE-26n-seg glasses box with calibrated synthetic eyes'
        self.info.update(detector=self.detector_backend, calibration=calibration)

    def predict(self, rgb):
        self.detector.frame, self.detector.last = rgb, None
        result = super().predict(rgb)
        result.update(yoloe_box=self.detector.last['box'], yoloe_confidence=self.detector.last['confidence'])
        if result.get('reason') == 'geometry_missing' and self.detector.last['box'] is None:
            result['reason'] = 'glasses_missing'
        return result
