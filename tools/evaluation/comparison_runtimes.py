"""PC runtimes for the comparison models that have no Nano bundle yet (M0r, M4, M5, M6).

They return the same fields as hw/nano_runtime.NanoRuntime.predict, so that
tools/evaluation/score_comparison_frames.py writes one frame-log format for every model.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


class ClipRuntime:
    """A run from camera_glasses.training.clip_view_comparison: optional YOLOE crop, then CLIP prompts."""

    def __init__(self, run, yoloe_onnx, device='cuda'):
        import onnxruntime as ort
        import torch
        from camera_glasses.training.clip_view_comparison import Encoder
        run = Path(run)
        self.config = json.loads((run / 'config.json').read_text())
        self.encoder = Encoder(self.config)
        checkpoint = run / 'checkpoint.pt'
        if self.config.get('train', True):
            self.encoder.trainable.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['trainable'])
        self.encoder.model.eval()
        self.device, self.torch = device, torch
        options = ort.SessionOptions(); options.intra_op_num_threads = 2
        self.detector = ort.InferenceSession(str(yoloe_onnx), sess_options=options, providers=['CPUExecutionProvider'])
        self.info = dict(run=str(run), view=self.config['view'], encoder=self.config['encoder'])

    def close(self):
        self.detector = None

    def predict(self, rgb):
        from camera_glasses.training.clip_view_comparison import square_crop
        from hw.yoloe_glasses_crop import detect_glasses
        start = perf_counter()
        image = Image.fromarray(rgb)
        box, detected, reason = None, start, 'scored'
        if self.config['view'] == 'yoloe_crop':
            box, _ = detect_glasses(self.detector, rgb)
            detected = perf_counter()
            if box is not None:
                image = image.crop(tuple(square_crop(box, image.size)))
            else:
                reason = 'full_frame_fallback'
        pixels = self.encoder.transform(image)[None].to(self.device)
        ready = perf_counter()
        with self.torch.no_grad():
            score = float(self.encoder.logits(pixels).float().softmax(1)[0, 1])
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
        done = perf_counter()
        return dict(camera_probability=score, reason=reason, estimated_glasses_box=box,
                    detector_ms=(detected - start) * 1000 if self.config['view'] == 'yoloe_crop' else None,
                    inference_ms=(done - ready) * 1000, pipeline_ms=(done - start) * 1000)


class YoloRuntime:
    """M4: the single YOLO11n ONNX model; the score comes from its most confident anchor."""

    def __init__(self, run):
        import onnxruntime as ort
        options = ort.SessionOptions(); options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(Path(run) / 'model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        self.size = json.loads((Path(run) / 'config.json').read_text())['image_size']
        self.info = dict(run=str(run))

    def close(self):
        self.session = None

    def predict(self, rgb):
        from camera_glasses.training.single_stage_yolo import image_score, letterbox_blob
        start = perf_counter()
        blob = letterbox_blob(rgb, self.size)
        ready = perf_counter()
        output = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0]
        score, confidence = image_score(output)
        done = perf_counter()
        # A one-stage detector always yields a score; a weak best box counts as "glasses not found" in section C.
        return dict(camera_probability=score, reason='scored' if confidence >= .25 else 'low_confidence_box',
                    detector_ms=None, inference_ms=(done - ready) * 1000, pipeline_ms=(done - start) * 1000)
