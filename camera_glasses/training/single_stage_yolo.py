"""M4 of the model comparison plan: one YOLO11n detector with two classes, trained on the same split.

Question: "YOLO 하나로 학습하면 되지 않나?" A single-stage detector finds the glasses and names the class
in one pass, without a separate crop and classifier.

Boxes: the dataset has no human box labels. The box is the automatic YuNet glasses ROI, the same weak
box that the DETR run (M2) used. Images without a ROI are left out of training and kept in evaluation.
Classes: 0 ordinary_glasses, 1 camera_glasses.
Image score: the anchor with the highest class confidence gives camera / (camera + ordinary), as M2 does
with its most confident query. The checkpoint is Ultralytics' best.pt, chosen on the validation split.
The test split is scored once after training.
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
from camera_glasses.training.dino_classifier import plot_confusion, plot_history
from camera_glasses.training.input_regions import now


def write_dataset(config, rows, root):
    for split in ('train', 'val', 'test'):
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'labels' / split).mkdir(parents=True, exist_ok=True)
    names = dict(train='train', validation='val', test='test')
    counts = dict(train=0, val=0, test=0, train_without_box=0)
    for row in rows:
        split = names[row['split']]
        geometry = row['geometry']
        if split == 'train' and geometry is None:
            counts['train_without_box'] += 1
            continue
        link = root / 'images' / split / f"{row['sample_id']}{Path(row['path']).suffix}"
        if not link.exists():
            link.symlink_to(row['path'])
        if geometry is not None:
            # View-cache geometry lives in a stretched 224 x 224 frame, so dividing by 224 normalizes it.
            x0, y0, x1, y1 = [v / 224 for v in geometry['roi']]
            (root / 'labels' / split / f"{row['sample_id']}.txt").write_text(
                f"{int(row['label'])} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}\n")
        counts[split] += 1
    (root / 'data.yaml').write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                    "names:\n  0: ordinary_glasses\n  1: camera_glasses\n")
    return counts


def image_score(output):
    """output: (4 + 2, anchors). Returns camera probability and the best class confidence."""
    classes = output[4:6]
    best = int(classes.max(0).argmax())
    ordinary, camera = float(classes[0, best]), float(classes[1, best])
    return camera / max(camera + ordinary, 1e-9), max(camera, ordinary)


def letterbox_blob(rgb, size=640):
    import cv2
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    w, h = round(width * scale), round(height * scale)
    left, top = round((size - w) / 2 - .1), round((size - h) / 2 - .1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top+h, left:left+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.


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
        rows = metadata['rows']
        record = provenance(config); record.update(torch=torch.__version__, device=torch.cuda.get_device_name())
        write_json(run / 'provenance.json', record)
        (run / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
        counts = write_dataset(config, rows, run / 'dataset')
        write_json(run / 'data-audit.json', dict(audit=metadata['audit'], counts=counts, test_used_for_selection=False,
                                                 box_ground_truth='automatic YuNet ROI; not human annotations'))
        model = YOLO(config['pretrained'])
        monitor = {split: [r for r in rows if r['split'] == split] for split in ('train', 'validation')}
        monitor['train'] = monitor['train'][::5]
        blobs = {}

        def epoch_metrics(trainer):
            # Image-level loss, accuracy and macro-F1 per epoch; validation uses all 1,500 images, train every 5th image.
            # Ultralytics fires this callback once more after training, for its final best.pt validation.
            # That call is not a new epoch, so it is skipped (it made retry2 fail validate_run).
            if trainer.epoch + 1 > config['epochs']:
                return
            network = (trainer.ema.ema if trainer.ema else trainer.model).eval()
            device = next(network.parameters()).device
            for split, group in monitor.items():
                labels, predictions, losses = [], [], []
                for start in range(0, len(group), 64):
                    batch = group[start:start + 64]
                    for row in batch:
                        if row['sample_id'] not in blobs:
                            blobs[row['sample_id']] = letterbox_blob(cv2.cvtColor(cv2.imread(row['path']), cv2.COLOR_BGR2RGB), config['image_size'])
                    images = torch.from_numpy(np.concatenate([blobs[r['sample_id']] for r in batch])).to(device)
                    with torch.no_grad():
                        output = network(images.half() if next(network.parameters()).dtype == torch.float16 else images)
                    output = (output[0] if isinstance(output, (list, tuple)) else output).float().cpu().numpy()
                    for row, values in zip(batch, output):
                        score, _ = image_score(values)
                        truth = int(row['label'])
                        labels.append(truth); predictions.append(int(score >= .5))
                        losses.append(-np.log(max(score if truth else 1 - score, 1e-7)))
                append_jsonl(run / 'metrics.jsonl', dict(epoch=trainer.epoch + 1, step=0, split=split,
                                                         monitored_images=len(group), **metrics(labels, predictions, float(np.mean(losses)))))

        model.add_callback('on_fit_epoch_end', epoch_metrics)
        model.train(data=str(run / 'dataset' / 'data.yaml'), epochs=config['epochs'], imgsz=config['image_size'],
                    batch=config['batch_size'], seed=config['seed'], deterministic=True, workers=config.get('workers', 8),
                    project=str(run), name='ultralytics', exist_ok=False, plots=True, verbose=False)
        best = run / 'ultralytics' / 'weights' / 'best.pt'
        # validate_run checks checkpoint.pt; it is a byte copy of the selected best.pt (retry3 failed without it).
        import shutil
        shutil.copyfile(best, run / 'checkpoint.pt')
        exported = YOLO(str(best)).export(format='onnx', imgsz=config['image_size'], opset=12, simplify=False, dynamic=False)
        onnx_path = run / 'model.onnx'
        Path(exported).replace(onnx_path)
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        name = session.get_inputs()[0].name
        # Per-epoch train / validation records in the common schema, from Ultralytics' results.csv.
        import csv
        for line in csv.DictReader((run / 'ultralytics' / 'results.csv').open()):
            line = {k.strip(): v for k, v in line.items()}
            append_jsonl(run / 'detector-epochs.jsonl', line)
        epochs = [{k.strip(): v for k, v in line.items()} for line in csv.DictReader((run / 'ultralytics' / 'results.csv').open())]
        # Ultralytics keeps best.pt by fitness = 0.1 mAP50 + 0.9 mAP50-95 on the validation split.
        best_epoch = int(max(epochs, key=lambda e: .1 * float(e['metrics/mAP50(B)']) + .9 * float(e['metrics/mAP50-95(B)']))['epoch'])
        final = {}
        for split in ('train', 'validation', 'test'):
            labels, predictions, scores, losses = [], [], [], []
            for row in [r for r in rows if r['split'] == split]:
                rgb = cv2.cvtColor(cv2.imread(row['path']), cv2.COLOR_BGR2RGB)
                score, confidence = image_score(session.run(None, {name: letterbox_blob(rgb, config['image_size'])})[0][0])
                truth = int(row['label'])
                labels.append(truth); scores.append(score); predictions.append(int(score >= .5))
                losses.append(-np.log(max(score if truth else 1 - score, 1e-7)))
                append_jsonl(run / f'{split}-predictions.jsonl', dict(sample_id=row['sample_id'], product_id=row['product_id'], truth=truth,
                             prediction=int(score >= .5), camera_probability=score, best_class_confidence=confidence))
            final[split] = metrics(labels, predictions, float(np.mean(losses)))
            write_json(run / f'{split}-final.json', final[split])
            plot_confusion(final[split], run / f'{split}-confusion.png')
        append_jsonl(run / 'metrics.jsonl', dict(epoch=best_epoch, step=0, split='test', evaluation='final_selected_checkpoint', **final['test']))
        plot_history(run)
        write_json(run / 'summary.json', dict(final=final, threshold=.5, best_epoch=best_epoch, onnx_sha256=sha256(onnx_path), checkpoint_sha256=sha256(run / 'checkpoint.pt'),
                   selection="Ultralytics best.pt by validation detection fitness", image_score=image_score.__doc__,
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
