"""Run the verified YOLOE/MobileCLIP pair on the Jetson using ONNX Runtime."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from hw.nano_runtime import sha256
from pipeline.image_views import BILINEAR


class DaepilRuntime:
    def __init__(self, bundle, threads=2):
        import onnxruntime as ort
        root = Path(bundle)
        paths = [root / name for name in ('yoloe-26n-seg.onnx', 'mobileclip-trained.onnx')]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.detector, self.classifier = [ort.InferenceSession(str(p), sess_options=options,
                                          providers=['CPUExecutionProvider']) for p in paths]
        self.info = dict(model_sha256=sha256(paths[1]), detector_sha256=sha256(paths[0]),
                         checkpoint_sha256='950a6d5a55987f89bdf66484e12a71dbe7e97e1feced985304be50c35564d0e4',
                         providers_used=['CPUExecutionProvider'], detector='YOLOE-26n-seg')

    def close(self):
        self.detector = None
        self.classifier = None

    def predict(self, rgb):
        start = perf_counter()
        height, width = rgb.shape[:2]
        scale = min(640 / width, 640 / height)
        w, h = round(width * scale), round(height * scale)
        left, top = round((640 - w) / 2 - .1), round((640 - h) / 2 - .1)
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top:top+h, left:left+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        output = self.detector.get_outputs()[0].name
        proposals = self.detector.run([output], {self.detector.get_inputs()[0].name: blob})[0][0]
        if proposals.shape not in ((37, 8400), (5, 8400)):
            raise ValueError('Expected single-class YOLOE box or segmentation proposals')
        # The highest-confidence box is the first retained box after sorted NMS.
        best = int(proposals[4].argmax())
        confidence = float(proposals[4, best])
        image = Image.fromarray(rgb)
        box = None
        if confidence >= .15:
            cx, cy, bw, bh = map(float, proposals[:4, best])
            x0, x1 = np.clip([(cx-bw/2-left)/scale, (cx+bw/2-left)/scale], 0, width)
            y0, y1 = np.clip([(cy-bh/2-top)/scale, (cy+bh/2-top)/scale], 0, height)
            half = .6 * max(x1-x0, y1-y0)
            cx, cy = (x0+x1)/2, (y0+y1)/2
            box = [max(0., cx-half),max(0., cy-half),min(width, cx+half),min(height, cy+half)]
            if box[2]-box[0] >= 1 and box[3]-box[1] >= 1:
                image = image.crop(tuple(box))
            else:
                box = None
        detected = perf_counter()
        w, h = image.size
        scale = 256 / min(w, h)
        w, h = max(256, int(w * scale)), max(256, int(h * scale))
        image = image.resize((w, h), BILINEAR)
        x, y = round((w-256)/2), round((h-256)/2)
        array = np.asarray(image.crop((x,y,x+256,y+256)))
        blob = np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        ready = perf_counter()
        logits = self.classifier.run(None, {self.classifier.get_inputs()[0].name: blob})[0][0]
        scores = np.exp(logits - logits.max())
        done = perf_counter()
        return dict(camera_probability=float(scores[1] / scores.sum()), reason='scored' if box else 'full_frame_fallback',
                    estimated_glasses_box=box, detector_confidence=confidence,
                    detector_ms=(detected-start)*1000, inference_ms=(done-ready)*1000, pipeline_ms=(done-start)*1000)
