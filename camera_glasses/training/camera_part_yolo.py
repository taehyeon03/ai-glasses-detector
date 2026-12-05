"""Light camera-part detector: YOLO11n trained on the glasses crop with automatic camera-part boxes.

Question: the zero-shot camera-part pipeline (OWLv2 + Grounding DINO + CLIP + zone prior) needs about
0.5 s per frame on the 5070ti GPU, which the Jetson Nano cannot run. Can one YOLO11n learn the same parts
from its labels and run on a small glasses crop?

Labels (automatic estimates, never human-confirmed): tools.annotation.zone_camera_parts output (zoned.jsonl).
  - parts weaker than the noise floor (the part score reached by 5% of training ordinary-glasses images)
    are dropped; only the training split sets the floor
  - camera-glasses rows: their zone-prior parts, class 0 camera_part
  - camera-glasses rows without any part are left out of train and validation (an unlabelled camera is not
    a negative), and are counted in data-audit.json
  - ordinary-glasses rows: no box (these products have no camera, so no part is the true answer)
Input: the glasses crop of the YuNet geometry (camera_glasses.inference.camera_parts.part_crop_window),
resized to image_size. The same crop rule is used at inference.
Image score: the highest camera_part confidence in the crop (0 without a detection).
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from camera_glasses.experiments.records import append_jsonl, metrics, provenance, sha256, write_json
from camera_glasses.inference.camera_parts import part_crop_window
from camera_glasses.training.dino_classifier import plot_confusion, plot_history
from camera_glasses.training.input_regions import now
from camera_glasses.training.single_stage_yolo import letterbox_blob


def crop_row(row, scale):
    from PIL import Image
    image = Image.open(row['path']).convert('RGB')
    window = part_crop_window([v * scale for v in row['geometry']['roi']], image.size)
    return image.crop(window), window


def write_dataset(config, rows, parts, root, scale):
    names = dict(train='train', validation='val', test='test')
    counts = {s: dict(images=0, boxes=0, ordinary=0, camera_without_part=0, without_geometry=0) for s in names.values()}
    for split in names.values():
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'labels' / split).mkdir(parents=True, exist_ok=True)
    for row in rows:
        split = names[row['split']]
        if not row.get('geometry'):
            counts[split]['without_geometry'] += 1
            continue
        found = parts.get(row['sample_id'], [])
        if row['label'] == 1 and not found:
            counts[split]['camera_without_part'] += 1
            if split != 'test':
                continue
        crop, (x0, y0, x1, y1) = crop_row(row, scale)
        crop.save(root / 'images' / split / f"{row['sample_id']}.jpg", quality=95)
        w, h = x1 - x0, y1 - y0
        lines = []
        for p in found if row['label'] == 1 else []:
            a, b, c, d = p['box_in_original']
            a, c = max(a, x0), min(c, x1)
            b, d = max(b, y0), min(d, y1)
            if c > a and d > b:
                lines.append(f"0 {((a + c) / 2 - x0) / w:.6f} {((b + d) / 2 - y0) / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}")
        (root / 'labels' / split / f"{row['sample_id']}.txt").write_text('\n'.join(lines) + ('\n' if lines else ''))
        counts[split]['images'] += 1
        counts[split]['boxes'] += len(lines)
        counts[split]['ordinary'] += int(row['label'] == 0)
    (root / 'data.yaml').write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                    "names:\n  0: camera_part\n")
    return counts


def image_score(output):
    """output: (4 + 1, anchors). Returns the highest camera_part confidence."""
    return float(output[4].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--runs', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    run = Path(args.runs); run.mkdir(parents=True, exist_ok=False)
    write_json(run / 'config.json', config)
    write_json(run / 'status.json', dict(state='running', started_at=now()))
    started = time.time()
    try:
        import cv2
        import onnxruntime as ort
        import torch
        from ultralytics import YOLO
        metadata = json.loads((Path(config['view_cache']) / 'metadata.json').read_text())
        if metadata['source_manifest_sha256'] != config['dataset_manifest_sha256']:
            raise ValueError('Dataset changed')
        rows, scale = metadata['rows'], 1024 / metadata['size']
        from tools.annotation.zone_camera_parts import score as part_score
        zoned = [json.loads(line) for line in Path(config['part_labels']).read_text().splitlines()]
        # Label noise floor: ordinary-glasses training images also receive weak parts. The floor is the part
        # score that 5% of the training ordinary-glasses images reach; weaker parts are dropped everywhere.
        ordinary = sorted((max((part_score(p, True) for p in r['parts']), default=0.) for r in zoned
                           if r['split'] == 'train' and r['label'] == 0), reverse=True)
        floor = ordinary[int(config.get('floor_fpr', .05) * len(ordinary))]
        parts = {r['sample_id']: [p for p in r['parts'] if part_score(p, True) >= floor] for r in zoned}
        record = provenance(config)
        record.update(torch=torch.__version__, device=torch.cuda.get_device_name(), part_labels_sha256=sha256(config['part_labels']),
                      part_score_floor=floor, part_score_floor_rule='train ordinary-glasses images at FPR 5%')
        write_json(run / 'provenance.json', record)
        (run / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
        counts = write_dataset(config, rows, parts, run / 'dataset', scale)
        write_json(run / 'data-audit.json', dict(audit=metadata['audit'], counts=counts, test_used_for_selection=False,
                                                 box_ground_truth='automatic camera-part estimates (zone prior); not human annotations'))
        model = YOLO(config['pretrained'])
        usable = [r for r in rows if r.get('geometry')]
        monitor = {split: [r for r in usable if r['split'] == split] for split in ('train', 'validation')}
        monitor['train'] = monitor['train'][::5]
        blobs = {}

        def blob(row):
            if row['sample_id'] not in blobs:
                crop, _ = crop_row(row, scale)
                blobs[row['sample_id']] = letterbox_blob(np.asarray(crop), config['image_size'])
            return blobs[row['sample_id']]

        def epoch_metrics(trainer):
            # Image-level loss, accuracy and macro-F1 per epoch (score = best part confidence, threshold 0.5).
            # The callback fires once more after training for the final validation; that call is skipped.
            if trainer.epoch + 1 > config['epochs']:
                return
            network = (trainer.ema.ema if trainer.ema else trainer.model).eval()
            device = next(network.parameters()).device
            for split, group in monitor.items():
                labels, predictions, losses = [], [], []
                for start in range(0, len(group), 64):
                    batch = group[start:start + 64]
                    images = torch.from_numpy(np.concatenate([blob(r) for r in batch])).to(device)
                    with torch.no_grad():
                        output = network(images.half() if next(network.parameters()).dtype == torch.float16 else images)
                    output = (output[0] if isinstance(output, (list, tuple)) else output).float().cpu().numpy()
                    for row, values in zip(batch, output):
                        score = image_score(values)
                        truth = int(row['label'])
                        labels.append(truth); predictions.append(int(score >= .5))
                        losses.append(-np.log(max(score if truth else 1 - score, 1e-7)))
                append_jsonl(run / 'metrics.jsonl', dict(epoch=trainer.epoch + 1, step=0, split=split,
                                                         monitored_images=len(group), **metrics(labels, predictions, float(np.mean(losses)))))

        model.add_callback('on_fit_epoch_end', epoch_metrics)
        model.train(data=str(run / 'dataset' / 'data.yaml'), epochs=config['epochs'], imgsz=config['image_size'],
                    batch=config['batch_size'], seed=config['seed'], deterministic=True, workers=config.get('workers', 8),
                    project=str(run), name='ultralytics', exist_ok=False, plots=True, verbose=False,
                    fliplr=.5, mosaic=config.get('mosaic', 1.0))
        best = run / 'ultralytics' / 'weights' / 'best.pt'
        import shutil
        shutil.copyfile(best, run / 'checkpoint.pt')
        exported = YOLO(str(best)).export(format='onnx', imgsz=config['image_size'], opset=12, simplify=False, dynamic=False)
        onnx_path = run / 'model.onnx'
        Path(exported).replace(onnx_path)
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        name = session.get_inputs()[0].name
        import csv
        epochs = [{k.strip(): v for k, v in line.items()} for line in csv.DictReader((run / 'ultralytics' / 'results.csv').open())]
        for line in epochs:
            append_jsonl(run / 'detector-epochs.jsonl', line)
        best_epoch = int(max(epochs, key=lambda e: .1 * float(e['metrics/mAP50(B)']) + .9 * float(e['metrics/mAP50-95(B)']))['epoch'])
        final = {}
        for split in ('train', 'validation', 'test'):
            labels, predictions, losses = [], [], []
            for row in [r for r in usable if r['split'] == split]:
                score = image_score(session.run(None, {name: blob(row)})[0][0])
                truth = int(row['label'])
                labels.append(truth); predictions.append(int(score >= .5))
                losses.append(-np.log(max(score if truth else 1 - score, 1e-7)))
                append_jsonl(run / f'{split}-predictions.jsonl', dict(sample_id=row['sample_id'], product_id=row['product_id'], truth=truth,
                             prediction=int(score >= .5), camera_probability=score))
            final[split] = metrics(labels, predictions, float(np.mean(losses)))
            write_json(run / f'{split}-final.json', final[split])
            plot_confusion(final[split], run / f'{split}-confusion.png')
        append_jsonl(run / 'metrics.jsonl', dict(epoch=best_epoch, step=0, split='test', evaluation='final_selected_checkpoint', **final['test']))
        plot_history(run)
        write_json(run / 'summary.json', dict(final=final, threshold=.5, best_epoch=best_epoch, onnx_sha256=sha256(onnx_path), checkpoint_sha256=sha256(run / 'checkpoint.pt'),
                   selection='Ultralytics best.pt by validation detection fitness on automatic part labels', image_score=image_score.__doc__,
                   rows_without_geometry='not scored here; the frame runtime counts them as ordinary glasses',
                   per_epoch_image_metrics='metrics.jsonl; detection losses and mAP per epoch in detector-epochs.jsonl',
                   jetson_validation='pending'))
        write_json(run / 'status.json', dict(state='completed', finished_at=now(), elapsed_seconds=time.time() - started))
        from tools.experiments.validate_run import validate
        write_json(run / 'record-validation.json', validate(run))
    except BaseException:
        write_json(run / 'status.json', dict(state='failed', finished_at=now(), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
