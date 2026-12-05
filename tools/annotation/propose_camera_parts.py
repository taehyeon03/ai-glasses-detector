"""Propose camera-part boxes on camera-glasses training images with zero-shot transformer detectors.

Question: can an open-vocabulary detector (OWLv2, Grounding DINO) find the camera lens of AI glasses
well enough to replace most of the manual box drawing?
The proposals are automatic estimates. They are never written as human-confirmed boxes.
A person (or, as a recorded fallback, Claude) reviews the overlays before any box is used for training.

Images: config 'splits' and 'labels' (default: camera-glasses rows of the training split).
With 'per_product' the same number of images is drawn per product with a fixed seed; without it every row is used.
Ordinary-glasses rows can be included: any camera part found on them is a labelling error by definition.
Each image is cropped around the automatic glasses ROI (YuNet geometry, 224-pixel coordinates in the
metadata) and enlarged, because the camera opening is only a few pixels wide in the full portrait.

Output (private, the images contain faces):
  RUN/proposals.jsonl   one row per image and detector, top boxes in original-image pixels
  RUN/overlays/*.jpg    crop with the top boxes of both detectors, numbered
  RUN/summary.json, RUN/provenance.json, RUN/status.json
"""
import argparse
import json
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from camera_glasses.experiments.records import append_jsonl, provenance, write_json

COLORS = dict(owlv2='red', grounding_dino='cyan')


def crop_box(roi, scale, size, pad_x=.35, pad_y=.9):
    x0, y0, x1, y1 = [v * scale for v in roi]
    w, h = x1 - x0, y1 - y0
    x0, x1 = max(0, x0 - pad_x * w), min(size[0], x1 + pad_x * w)
    y0, y1 = max(0, y0 - pad_y * h), min(size[1], y1 + pad_y * h)
    return [int(x0), int(y0), int(x1), int(y1)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.


def nms(boxes, limit, overlap=.3):
    kept = []
    for b in sorted(boxes, key=lambda b: -b['score']):
        if all(iou(b['box'], k['box']) < overlap for k in kept):
            kept.append(b)
        if len(kept) == limit:
            break
    return kept


class Owl:
    def __init__(self, name, queries, device):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.queries, self.device = torch, queries, device
        self.processor = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()

    def __call__(self, image):
        inputs = self.processor(text=[self.queries], images=image, return_tensors='pt').to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        side = max(image.size)  # OWLv2 pads the image to a square
        res = self.processor.post_process_grounded_object_detection(out, threshold=0., target_sizes=[(side, side)])[0]
        return [dict(box=[float(v) for v in b], score=float(s), query=self.queries[int(l)])
                for b, s, l in zip(res['boxes'], res['scores'], res['labels'])]


class GroundingDino:
    def __init__(self, name, prompt, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch, self.prompt, self.device = torch, prompt, device
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()

    def __call__(self, image):
        inputs = self.processor(images=image, text=self.prompt, return_tensors='pt').to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=.05, text_threshold=.05, target_sizes=[image.size[::-1]])[0]
        labels = res.get('text_labels', res.get('labels'))
        return [dict(box=[float(v) for v in b], score=float(s), query=str(l))
                for b, s, l in zip(res['boxes'], res['scores'], labels)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} exists; choose a new run id')
    (out / 'overlays').mkdir(parents=True)
    write_json(out / 'provenance.json', provenance(config))
    write_json(out / 'status.json', dict(state='running'))
    start = time.time()
    try:
        meta = json.loads(Path(config['metadata_path']).read_text())
        scale = 1024 / meta['size']
        by_product = defaultdict(list)
        for r in meta['rows']:
            if (r['split'] in config.get('splits', [config.get('split')]) and r['label'] in config.get('labels', [1])
                    and r.get('geometry')):
                by_product[r['product_id']].append(r)
        rng = random.Random(config['seed'])
        if config.get('per_product'):
            chosen = [r for p in sorted(by_product) for r in rng.sample(sorted(by_product[p], key=lambda r: r['sample_id']),
                                                                        config['per_product'])]
        else:  # every matching row; rows without a glasses geometry are counted in the summary
            chosen = sorted((r for rows in by_product.values() for r in rows), key=lambda r: r['sample_id'])
        detectors = dict(owlv2=Owl(config['owlv2'], config['owlv2_queries'], config['device']),
                         grounding_dino=GroundingDino(config['grounding_dino'], config['grounding_dino_prompt'], config['device']))
        for n, r in enumerate(chosen):
            image = Image.open(r['path']).convert('RGB')
            cb = crop_box(r['geometry']['roi'], scale, image.size)
            crop = image.crop(cb)
            f = config['crop_long_side'] / max(crop.size)
            crop = crop.resize((round(crop.size[0] * f), round(crop.size[1] * f)), Image.BICUBIC)
            overlay_boxes = {}
            for name, detector in detectors.items():
                found = [b for b in detector(crop) if (b['box'][2] - b['box'][0]) < config['max_box_fraction'] * crop.size[0]]
                top = nms(found, config['top_k'])
                for b in top:
                    b['box_in_original'] = [cb[0] + b['box'][0] / f, cb[1] + b['box'][1] / f,
                                            cb[0] + b['box'][2] / f, cb[1] + b['box'][3] / f]
                overlay_boxes[name] = top[:config['draw_k']]
                append_jsonl(out / 'proposals.jsonl', dict(sample_id=r['sample_id'], product_id=r['product_id'],
                                                           split=r['split'], crop_in_original=cb, crop_scale=f,
                                                           detector=name, boxes=top, truth='automatic estimate, not reviewed'))
            if n < config.get('overlay_limit', len(chosen)):
                overlay = crop.copy()
                draw = ImageDraw.Draw(overlay)
                for name, boxes in overlay_boxes.items():
                    for i, box in enumerate(boxes, start=1):
                        draw.rectangle(box['box'], outline=COLORS[name], width=3)
                        x0, y0 = box['box'][:2]
                        draw.text((x0 + 2, y0 - 12), f"{name[0]}{i}", fill=COLORS[name])
                overlay.save(out / 'overlays' / f'{n:03d}-{r["product_id"][:8]}-{r["sample_id"][:8]}.jpg', quality=92)
            if (n + 1) % 100 == 0 or n + 1 == len(chosen):
                print(n + 1, len(chosen), flush=True)
        without_geometry = sum(1 for r in meta['rows'] if r['label'] in config.get('labels', [1]) and not r.get('geometry'))
        summary = dict(images=len(chosen), products=len(by_product), rows_without_geometry=without_geometry, detectors=list(detectors),
                       elapsed_seconds=time.time() - start, review='pending')
        write_json(out / 'summary.json', summary)
        write_json(out / 'status.json', dict(state='completed', elapsed_seconds=time.time() - start))
    except Exception:
        write_json(out / 'status.json', dict(state='failed', error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
