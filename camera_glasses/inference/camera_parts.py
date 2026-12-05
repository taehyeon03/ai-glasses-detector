"""Decide camera glasses from camera parts alone: the zero-shot camera-part pipeline as one runtime.

Steps (fixed on 2026-12-05 with the 60-image training sample, see experiments/camera_part_localization):
  1. YuNet face landmarks on a 224 letterbox give the glasses geometry (the same rule as the dataset views).
  2. The glasses region is cropped and enlarged; OWLv2 and Grounding DINO propose small boxes.
  3. Boxes on which both detectors agree are kept; CLIP gives each box a camera probability.
  4. The zone prior keeps at most one box in each of the left, right and centre zones and at most two boxes.
     Tall boxes and wide side boxes are dropped.
The image score is the highest part score (OWLv2 x Grounding DINO x CLIP camera probability), or 0 without parts.
'camera_probability' carries that score for the shared frame-log format; it is not a calibrated probability.
"""
import time

import cv2
import numpy as np
from PIL import Image

from camera_glasses.data.image_transforms import geometry as landmark_geometry
from tools.annotation.filter_camera_parts import PROMPTS, features
from tools.annotation.propose_camera_parts import GroundingDino, Owl, iou, nms
from tools.annotation.zone_camera_parts import zone_of, zones

DEFAULTS = dict(owlv2='google/owlv2-base-patch16-ensemble',
                owlv2_queries=['a small camera lens on the frame of eyeglasses', 'a tiny camera on glasses', 'a camera lens'],
                grounding_dino='IDEA-Research/grounding-dino-tiny',
                grounding_dino_prompt='small camera lens on glasses frame. tiny camera.',
                clip='openai/clip-vit-large-patch14', crop_long_side=960, max_box_fraction=.25, top_k=5,
                agree_iou=.3, max_width=.08, context=2.5, max_parts=2, max_depth=.9, max_tall=1.3, max_wide_side=1.6)


def letterbox(rgb, size=224):
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, left, top


def part_crop_window(roi, size, pad_x=.3, pad_y=.6):
    """Glasses crop of the light camera-part detector (camera_glasses.training.camera_part_yolo), in pixels."""
    x0, y0, x1, y1 = roi
    w, h = x1 - x0, y1 - y0
    return [int(max(0, x0 - pad_x * w)), int(max(0, y0 - pad_y * h)), int(min(size[0], x1 + pad_x * w)), int(min(size[1], y1 + pad_y * h))]


def face_geometry(detector, rgb):
    """YuNet on a 224 letterbox, largest face, geometry mapped back to original pixels (None without a face)."""
    small, s, left, top = letterbox(rgb)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    detector.setScoreThreshold(.6)
    _, faces = detector.detect(bgr)
    if faces is None:
        detector.setScoreThreshold(.3)
        _, faces = detector.detect(bgr)
    if faces is None or not len(faces):
        return None
    info = landmark_geometry(max(faces, key=lambda f: f[2] * f[3]), 224)
    return None if info is None else to_original(info, s, left, top)


def to_original(geometry, s, left, top):
    """Map a 224-letterbox geometry to original pixels, so that the zone rule can use scale 1."""
    def box(b):
        return [(b[0] - left) / s, (b[1] - top) / s, (b[2] - left) / s, (b[3] - top) / s]
    return dict(roi=box(geometry['roi']), regions={k: box(v) for k, v in geometry['regions'].items()})


class CameraPartRuntime:
    def __init__(self, yunet_path, device='cuda', **options):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch, self.o, self.device = torch, dict(DEFAULTS, **options), device
        self.detector = cv2.FaceDetectorYN.create(str(yunet_path), '', (224, 224), .6, .3, 5000)
        self.owl = Owl(self.o['owlv2'], self.o['owlv2_queries'], device)
        self.dino = GroundingDino(self.o['grounding_dino'], self.o['grounding_dino_prompt'], device)
        self.clip = CLIPModel.from_pretrained(self.o['clip']).to(device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(self.o['clip'])
        self.kinds, texts = zip(*[(k, t) for k, ts in PROMPTS.items() for t in ts])
        with torch.no_grad():
            t = features(self.clip.get_text_features(**self.clip_processor(text=list(texts), return_tensors='pt', padding=True).to(device)))
            self.text = t / t.norm(dim=-1, keepdim=True)

    def geometry(self, rgb, geometry=None, scale=1.):
        """Return geometry in original pixels. A dataset row passes its stored geometry and scale."""
        if geometry is not None:
            g = {k: [v * scale for v in b] for k, b in geometry['regions'].items()}
            return dict(roi=[v * scale for v in geometry['roi']], regions=g)
        return face_geometry(self.detector, rgb)

    def parts(self, rgb, geo):
        o = self.o
        image = Image.fromarray(rgb)
        x0, y0, x1, y1 = geo['roi']
        w, h = x1 - x0, y1 - y0
        cb = [int(max(0, x0 - .35 * w)), int(max(0, y0 - .9 * h)), int(min(image.width, x1 + .35 * w)), int(min(image.height, y1 + .9 * h))]
        crop = image.crop(cb)
        f = o['crop_long_side'] / max(crop.size)
        crop = crop.resize((round(crop.size[0] * f), round(crop.size[1] * f)), Image.BICUBIC)
        found = {}
        for name, det in (('owlv2', self.owl), ('grounding_dino', self.dino)):
            boxes = [b for b in det(crop) if b['box'][2] - b['box'][0] < o['max_box_fraction'] * crop.size[0]]
            found[name] = nms(boxes, o['top_k'])
        small = lambda b: b['box'][2] - b['box'][0] <= o['max_width'] * crop.size[0]
        agreed = []
        for a in filter(small, found['owlv2']):
            best = max(filter(small, found['grounding_dino']), key=lambda b: iou(a['box'], b['box']), default=None)
            if best and iou(a['box'], best['box']) >= o['agree_iou'] and all(iou(a['box'], k['crop_box']) < .3 for k in agreed):
                box = [(p + q) / 2 for p, q in zip(a['box'], best['box'])]
                agreed.append(dict(crop_box=box, box_in_original=[cb[0] + box[0] / f, cb[1] + box[1] / f, cb[0] + box[2] / f, cb[1] + box[3] / f],
                                   owlv2_score=a['score'], grounding_dino_score=best['score']))
        z = zones(dict(roi=geo['roi'], regions=geo['regions']), 1., o['max_depth'])
        best = {}
        for b in agreed:
            bx0, by0, bx1, by1 = b['box_in_original']
            tall = (by1 - by0) / max(bx1 - bx0, 1e-6)
            name = zone_of(b['box_in_original'], z)
            if not name or tall > o['max_tall'] or (name != 'centre' and 1 / tall > o['max_wide_side']):
                continue
            cx, cy, s = (bx0 + bx1) / 2, (by0 + by1) / 2, max(bx1 - bx0, by1 - by0) * o['context'] / 2
            patch = image.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s)))
            with self.torch.no_grad():
                v = features(self.clip.get_image_features(**self.clip_processor(images=patch, return_tensors='pt').to(self.device)))
                p = (100 * (v / v.norm(dim=-1, keepdim=True)) @ self.text.T).softmax(-1)[0].tolist()
            camera = sum(q for k, q in zip(self.kinds, p) if k == 'camera')
            b.update(zone=name, clip_camera=camera, score=b['owlv2_score'] * b['grounding_dino_score'] * camera)
            if name not in best or b['score'] > best[name]['score']:
                best[name] = b
        return sorted(best.values(), key=lambda b: -b['score'])[:o['max_parts']]

    def predict(self, rgb, geometry=None, scale=1.):
        start = time.perf_counter()
        geo = self.geometry(rgb, geometry, scale)
        detect = (time.perf_counter() - start) * 1000
        if geo is None:
            return dict(camera_probability=None, reason='no_face', detector_ms=detect, pipeline_ms=detect)
        parts = self.parts(rgb, geo)
        total = (time.perf_counter() - start) * 1000
        score = parts[0]['score'] if parts else 0.
        return dict(camera_probability=score, reason='scored', parts=parts, detector_ms=detect,
                    inference_ms=total - detect, pipeline_ms=total)

    def close(self):
        pass


class CameraPartYoloRuntime:
    """The light camera-part detector on a frame: YuNet geometry, glasses crop, YOLO11n ONNX, best part confidence."""

    def __init__(self, run, yunet_path, providers=('CPUExecutionProvider',)):
        import json
        from pathlib import Path

        import onnxruntime as ort
        self.size = json.loads((Path(run) / 'config.json').read_text())['image_size']
        self.detector = cv2.FaceDetectorYN.create(str(yunet_path), '', (224, 224), .6, .3, 5000)
        self.session = ort.InferenceSession(str(Path(run) / 'model.onnx'), providers=list(providers))
        self.name = self.session.get_inputs()[0].name

    def predict(self, rgb):
        from camera_glasses.training.single_stage_yolo import letterbox_blob
        start = time.perf_counter()
        geo = face_geometry(self.detector, rgb)
        detect = (time.perf_counter() - start) * 1000
        if geo is None:
            return dict(camera_probability=None, reason='no_face', detector_ms=detect, pipeline_ms=detect)
        x0, y0, x1, y1 = part_crop_window(geo['roi'], (rgb.shape[1], rgb.shape[0]))
        t = time.perf_counter()
        output = self.session.run(None, {self.name: letterbox_blob(rgb[y0:y1, x0:x1], self.size)})[0][0]
        inference = (time.perf_counter() - t) * 1000
        return dict(camera_probability=float(output[4].max()), reason='scored', detector_ms=detect,
                    inference_ms=inference, pipeline_ms=(time.perf_counter() - start) * 1000)

    def close(self):
        pass
