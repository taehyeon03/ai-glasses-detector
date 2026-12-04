"""Train the CLIP-style classifiers of the model comparison plan with M0's recipe.

Plan: 모델비교_실험계획_평가기준표.pdf, models M0, M5 and M6.
M0 is 대필's YOLOE crop + MobileCLIP-S0. Its recipe, read from his evidence bundle, has three stages:
  1 pilot        whole image, all 7,000 training images, lr 3e-5, 1 epoch
  2 jitter_crop  YOLOE square crop (padding 0.2) with jitter, 1,000 sampled images, lr 1e-5, 1 epoch
  3 motion_blur  stage 2 plus horizontal motion blur with probability 0.5, same images, lr 1e-5, 1 epoch
All stages: AdamW, weight decay 0.01, batch 24, bfloat16, image encoder trainable, text prompts frozen.

This script changes one thing at a time:
  view    'yoloe_crop' (M0 reproduction, M6) or 'full' (M5: no crop in stages 2 and 3)
  encoder 'mobileclip_s0' (M0, M5) or 'clip_vit_b32' (M6)
M0 is retrained here too, so that M5 and M6 differ from the reproduced M0 only in the named factor.
Our 1,000-image sample uses the same rule (500 per class, random.Random(42)) but our row order,
so it is not the same 1,000 images as 대필's run.
Validation chooses nothing inside the run; the test split is evaluated once after the last stage.
"""
import argparse
import json
import math
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from camera_glasses.experiments.records import append_jsonl, metrics, provenance, sha256, write_json
from camera_glasses.training.dino_classifier import plot_confusion, plot_history
from camera_glasses.training.input_regions import now

PROMPTS = ['a photo of a person wearing ordinary glasses without a built-in camera',
           'a photo of a person wearing glasses with a built-in camera']
PADDING = .2
SOURCE_SIZE = 480
STAGES = [dict(name='pilot', view='full', images='all', lr=3e-5, jitter=False, blur=False),
          dict(name='jitter_crop', view=None, images='sample', lr=1e-5, jitter=True, blur=False),
          dict(name='motion_blur', view=None, images='sample', lr=1e-5, jitter=True, blur=True)]


def square_crop(box, size):
    """대필's scripts/prepare_yoloe_crops.square_crop."""
    width, height = size
    x0, y0, x1, y1 = box
    side = min(width, height, math.ceil(max(x1 - x0, y1 - y0) * (1 + PADDING)))
    left = max(0, min(width - side, math.floor((x0 + x1 - side) / 2)))
    top = max(0, min(height - side, math.floor((y0 + y1 - side) / 2)))
    return [left, top, left + side, top + side]


def jittered(box, region, size, rng):
    """대필's continue_mobileclip.CropImages jitter; 'region' is the unjittered square crop."""
    x0, y0, x1, y1 = box
    base = region[2] - region[0]
    side = min(*size, math.ceil(base * rng.uniform(.92, 1.20)))
    cx = (x0 + x1) / 2 + base * rng.uniform(-.05, .05)
    cy = (y0 + y1) / 2 + base * rng.uniform(-.05, .05)
    left = max(0, min(size[0] - side, math.floor(cx - side / 2)))
    top = max(0, min(size[1] - side, math.floor(cy - side / 2)))
    return [left, top, left + side, top + side]


def motion_blur(image, rng):
    """대필's train_motion_blur: probability 0.5, kernel 0.8-2.5% of the width, odd, at least 3."""
    if rng.random() >= .5:
        return image
    length = max(3, round(image.width * rng.uniform(.008, .025)))
    length += length % 2 == 0
    kernel = np.full((1, length), 1 / length, dtype=np.float32)
    return Image.fromarray(cv2.filter2D(np.asarray(image), -1, kernel))


def prepare_sources(config, rows, needed):
    """Decode the originals once: a 480 px whole image for every row and a full-resolution crop context."""
    root = Path(config['source_cache'])
    if (root / 'ready.json').exists():
        return root
    from concurrent.futures import ThreadPoolExecutor
    import onnxruntime as ort
    from hw.yoloe_glasses_crop import detect_glasses
    (root / 'context').mkdir(parents=True, exist_ok=True)
    full = np.lib.format.open_memmap(root / 'full.npy', mode='w+', dtype=np.uint8, shape=(len(rows), SOURCE_SIZE, SOURCE_SIZE, 3))
    options = ort.SessionOptions(); options.intra_op_num_threads = 4
    session = ort.InferenceSession(config['yoloe_onnx'], sess_options=options, providers=['CPUExecutionProvider'])
    boxes = {}

    def decode(index):
        image = Image.open(rows[index]['path']).convert('RGB')
        return index, image

    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, (index, image) in enumerate(pool.map(decode, sorted(needed))):
            full[index] = np.asarray(image.resize((SOURCE_SIZE, SOURCE_SIZE), Image.Resampling.BILINEAR))
            box, confidence = detect_glasses(session, np.asarray(image))
            entry = dict(box=box, confidence=confidence, size=list(image.size))
            if box is not None:
                region = square_crop(box, image.size)
                # Keep every pixel that a jittered crop can reach: side up to 1.2x plus a 5% shift.
                side = region[2] - region[0]
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                reach = math.ceil(side * 1.2 / 2 + side * .05) + 2
                context = [max(0, math.floor(cx - reach)), max(0, math.floor(cy - reach)),
                           min(image.width, math.ceil(cx + reach)), min(image.height, math.ceil(cy + reach))]
                np.save(root / 'context' / f'{index}.npy', np.asarray(image.crop(tuple(context))))
                entry.update(region=region, context=context)
            boxes[index] = entry
            if count % 500 == 0:
                print(f'sources {count}/{len(needed)}', flush=True)
    full.flush()
    write_json(root / 'boxes.json', {str(k): v for k, v in boxes.items()})
    write_json(root / 'ready.json', dict(rows=len(needed), yoloe_sha256=sha256(config['yoloe_onnx']), padding=PADDING,
                                         source_size=SOURCE_SIZE, crop_context='square crop reach for side x1.2 and shift 5%'))
    return root


class Views(Dataset):
    def __init__(self, rows, indices, root, view, transform, seed=None, jitter=False, blur=False):
        self.rows, self.indices, self.root, self.view = rows, indices, Path(root), view
        self.transform, self.seed, self.jitter, self.blur = transform, seed, jitter, blur
        self.boxes = json.loads((self.root / 'boxes.json').read_text())
        self.full = None

    def __len__(self):
        return len(self.indices)

    def image(self, index):
        entry = self.boxes[str(index)]
        rng = random.Random(self.seed + index) if self.seed is not None else None
        if self.view == 'yoloe_crop' and entry['box'] is not None:
            region = jittered(entry['box'], entry['region'], entry['size'], rng) if self.jitter else entry['region']
            context = Image.fromarray(np.load(self.root / 'context' / f'{index}.npy'))
            x, y = entry['context'][:2]
            return context.crop((region[0] - x, region[1] - y, region[2] - x, region[3] - y)), rng
        if self.full is None:
            self.full = np.load(self.root / 'full.npy', mmap_mode='r')
        image = Image.fromarray(np.asarray(self.full[index]))
        if self.jitter:
            # Without a crop, the jitter moves and scales a window over the whole frame with the same rule.
            scale = SOURCE_SIZE / entry['size'][0]
            whole = [0, 0, SOURCE_SIZE, SOURCE_SIZE]
            image = image.crop(tuple(jittered(whole, whole, (SOURCE_SIZE, SOURCE_SIZE), rng)))
        return image, rng

    def __getitem__(self, position):
        index = self.indices[position]
        image, rng = self.image(index)
        if self.blur:
            image = motion_blur(image, rng)
        return self.transform(image), int(self.rows[index]['label']), index


class Encoder:
    def __init__(self, config):
        self.kind = config['encoder']
        if self.kind == 'mobileclip_s0':
            import mobileclip
            model, _, transform = mobileclip.create_model_and_transforms('mobileclip_s0', pretrained=config['mobileclip_weights'],
                                                                        device='cuda', reparameterize=False)
            tokens = mobileclip.get_tokenizer('mobileclip_s0')(PROMPTS).cuda()
            self.model, self.transform, self.trainable = model, transform, model.image_encoder
            with torch.no_grad():
                self.text = model.encode_text(tokens, normalize=True).float()
                self.scale = model.logit_scale.exp().clamp(max=100).detach()
        else:
            from transformers import CLIPModel, CLIPProcessor
            model = CLIPModel.from_pretrained(config['clip_dir'], local_files_only=True).cuda()
            processor = CLIPProcessor.from_pretrained(config['clip_dir'], local_files_only=True)
            self.model, self.trainable = model, model.vision_model
            self.transform = lambda image: processor(images=image, return_tensors='pt')['pixel_values'][0]
            with torch.no_grad():
                tokens = processor(text=PROMPTS, return_tensors='pt', padding=True).to('cuda')
                self.text = F.normalize(projected(model.get_text_features(**tokens)).float(), dim=-1)
                self.scale = model.logit_scale.exp().clamp(max=100).detach()
        self.model.requires_grad_(False)
        self.trainable.requires_grad_(True)
        self.model.eval()

    def logits(self, images):
        if self.kind == 'mobileclip_s0':
            features = self.model.encode_image(images, normalize=True)
        else:
            features = F.normalize(projected(self.model.get_image_features(pixel_values=images)), dim=-1)
        return self.scale * (features.float() @ self.text.T)


def projected(output):
    """transformers 5 returns an output object; its pooler_output is the projected CLIP embedding."""
    return output if torch.is_tensor(output) else output.pooler_output


def run_loader(encoder, loader, run, stage, epoch, step, optimizer=None):
    training = optimizer is not None
    encoder.model.train(training)
    labels, scores, total, count, indices = [], [], 0., 0, []
    with torch.set_grad_enabled(training):
        for images, targets, index in loader:
            images, targets = images.cuda(non_blocking=True), targets.cuda(non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=training):
                logits = encoder.logits(images)
            loss = F.cross_entropy(logits.float(), targets)
            if training:
                if not torch.isfinite(loss):
                    raise RuntimeError('Training loss is not finite')
                loss.backward(); optimizer.step(); step += 1
                append_jsonl(run / 'steps.jsonl', dict(epoch=epoch, stage=stage, step=step, loss=loss.item(),
                                                       lr=optimizer.param_groups[0]['lr']))
            total += loss.item() * len(targets); count += len(targets)
            labels += targets.tolist(); scores += logits.detach().float().softmax(1)[:, 1].tolist(); indices += index.tolist()
    predictions = [int(s >= .5) for s in scores]
    return metrics(labels, predictions, total / count), scores, predictions, indices, step


def train(config, run):
    seed = config['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    metadata = json.loads((Path(config['view_cache']) / 'metadata.json').read_text())
    if metadata['source_manifest_sha256'] != config['dataset_manifest_sha256']:
        raise ValueError('Dataset changed')
    rows = metadata['rows']
    split = {s: [i for i, r in enumerate(rows) if r['split'] == s] for s in ['train', 'validation', 'test']}
    rng = random.Random(seed)
    sample = []
    for label in ('0', '1'):
        sample += rng.sample([i for i in split['train'] if str(rows[i]['label']) == label], 500)
    record = provenance(config)
    record.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    write_json(run / 'provenance.json', record)
    (run / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    write_json(run / 'data-audit.json', dict(audit=metadata['audit'], sample_1000=sorted(rows[i]['sample_id'] for i in sample),
                                             test_used_for_selection=False))
    root = prepare_sources(config, rows, set(range(len(rows))))
    encoder = Encoder(config)
    write_json(run / 'model.json', dict(encoder=config['encoder'], view=config['view'],
               parameters=sum(p.numel() for p in encoder.model.parameters()),
               trainable_parameters=sum(p.numel() for p in encoder.trainable.parameters())))
    options = dict(batch_size=config['batch_size'], num_workers=config.get('workers', 8), pin_memory=True)
    step = 0
    stages = STAGES if config.get('train', True) else []
    for epoch, stage in enumerate(stages, 1):
        view = stage['view'] or config['view']
        indices = split['train'] if stage['images'] == 'all' else sample
        data = Views(rows, indices, root, view, encoder.transform, seed, stage['jitter'], stage['blur'])
        loader = DataLoader(data, shuffle=True, generator=torch.Generator().manual_seed(seed), **options)
        optimizer = torch.optim.AdamW(encoder.trainable.parameters(), lr=stage['lr'], weight_decay=.01)
        started = time.time()
        result, _, _, _, step = run_loader(encoder, loader, run, stage['name'], epoch, step, optimizer)
        append_jsonl(run / 'metrics.jsonl', dict(epoch=epoch, step=step, split='train', stage=stage['name'], view=view,
                                                 note='metrics on augmented training batches during the update', **result))
        evaluation_view = view
        result, _, _, _, _ = run_loader(encoder, DataLoader(Views(rows, split['validation'], root, evaluation_view, encoder.transform), **options),
                                        run, stage['name'], epoch, step)
        append_jsonl(run / 'metrics.jsonl', dict(epoch=epoch, step=step, split='validation', stage=stage['name'], view=view, **result))
        print(f"{config['experiment_id']} stage={stage['name']} val_f1={result['macro_f1']:.4f} fpr={result['false_positive_rate']:.4f} "
              f"recall={result['camera_recall']:.4f} seconds={time.time()-started:.1f}", flush=True)
    torch.save(dict(trainable=encoder.trainable.state_dict(), config=config, stages=[s['name'] for s in stages]), run / 'checkpoint.pt')
    boxes = json.loads((root / 'boxes.json').read_text())
    final = {}
    for name in ['train', 'validation', 'test']:
        data = Views(rows, split[name], root, config['view'], encoder.transform)
        result, scores, predictions, indices, _ = run_loader(encoder, DataLoader(data, **options), run, 'final', len(stages), step)
        final[name] = result
        write_json(run / f'{name}-final.json', result)
        if not stages and name != 'test':
            append_jsonl(run / 'metrics.jsonl', dict(epoch=0, step=0, split=name, evaluation='zero_shot', **result))
        plot_confusion(result, run / f'{name}-confusion.png')
        for index, score, prediction in zip(indices, scores, predictions):
            append_jsonl(run / f'{name}-predictions.jsonl', dict(sample_id=rows[index]['sample_id'], product_id=rows[index]['product_id'],
                         truth=int(rows[index]['label']), prediction=prediction, camera_probability=score,
                         glasses_found=boxes[str(index)]['box'] is not None))
    append_jsonl(run / 'metrics.jsonl', dict(epoch=len(stages), step=step, split='test', evaluation='final_checkpoint', **final['test']))
    write_json(run / 'summary.json', dict(final=final, threshold=.5, stages=stages, best_epoch=len(stages), view=config['view'], encoder=config['encoder'],
               selection='no checkpoint selection: the last stage is used, as in M0', checkpoint_sha256=sha256(run / 'checkpoint.pt'),
               jetson_validation='pending'))
    if stages:
        plot_history(run)
    else:
        plot_evaluation(final, run / 'evaluation.png')


def plot_evaluation(final, path):
    """Figure for a run without training: macro-F1, FPR and recall on each split at threshold 0.5."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = ['macro_f1', 'false_positive_rate', 'camera_recall']
    figure, axis = plt.subplots(figsize=(6, 3.2))
    for offset, split in enumerate(['train', 'validation', 'test']):
        axis.bar([i + offset * .27 for i in range(len(keys))], [final[split][k] for k in keys], width=.27, label=split)
    axis.set_xticks([i + .27 for i in range(len(keys))], keys)
    axis.set_ylim(0, 1); axis.legend(fontsize=8); axis.set_title('zero-shot evaluation at threshold 0.5')
    figure.tight_layout(); figure.savefig(path, dpi=130); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--runs', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    config['epochs'] = len(STAGES) if config.get('train', True) else 0
    config['evaluation_only'] = not config.get('train', True)
    run = Path(args.runs); run.mkdir(parents=True, exist_ok=False)
    write_json(run / 'config.json', config)
    write_json(run / 'status.json', dict(state='running', started_at=now()))
    started = time.time()
    try:
        train(config, run)
        write_json(run / 'status.json', dict(state='completed', finished_at=now(), elapsed_seconds=time.time() - started))
        from tools.experiments.validate_run import validate
        write_json(run / 'record-validation.json', validate(run))
    except BaseException:
        write_json(run / 'status.json', dict(state='failed', finished_at=now(), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
