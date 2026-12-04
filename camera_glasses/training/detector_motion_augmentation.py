"""Retrain DINO head, MobileNet and DETR with 대필's crop jitter and motion blur.

Only the training augmentation changes. Each model keeps its architecture, input size,
optimizer, schedule, epochs, seed and checkpoint rule from the run that it is compared with:
- DINO: frozen DINOv2-S with the PartMIL head (runs/region-proof-controls-20261130/anatomical-s42).
- MobileNetV3-Small on the ROI crop (runs/mobile-evidence-20261127/mobilenet-roi_crop-s44).
- DETR ResNet-50 on the full letterboxed image with a weak ROI box (runs/detr-glasses-20261202).

Training images are rebuilt from the original files every epoch, so the jitter can reach pixels
outside the cached crop. Train, validation and test metrics use the unaugmented cached inputs,
which are the same inputs that the compared runs used. The test split is evaluated once after
the checkpoint is chosen by validation macro-F1.
"""
import argparse
import json
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from camera_glasses.data import detector_motion_augmentation as aug
from camera_glasses.data.aspect_ratio import letterbox, original_box
from camera_glasses.data.image_transforms import MEAN_RGB, local_views
from camera_glasses.experiments.records import append_jsonl, metrics, provenance, sha256, write_json
from camera_glasses.training.dino_classifier import plot_confusion, plot_history
from camera_glasses.training.input_regions import now


FULL_SIZE = 480


def context_box(info, size=224):
    """The area that any jittered ROI or part can reach, in the stretched size x size frame."""
    regions = aug_regions(info)
    x0, y0 = min(b[0] for b in regions), min(b[1] for b in regions)
    x1, y1 = max(b[2] for b in regions), max(b[3] for b in regions)
    rx0, ry0, rx1, ry1 = info['roi']
    cx, cy, rw, rh = (rx0 + rx1) / 2, (ry0 + ry1) / 2, rx1 - rx0, ry1 - ry0
    scale = aug.SCALE[1] + .05
    return [cx - (cx - x0) * scale - aug.SHIFT * rw - 2, cy - (cy - y0) * scale - aug.SHIFT * rh - 2,
            cx + (x1 - cx) * scale + aug.SHIFT * rw + 2, cy + (y1 - cy) * scale + aug.SHIFT * rh + 2]


def aug_regions(info):
    from camera_glasses.data.image_transforms import add_bridge_region
    regions = add_bridge_region(info)['regions']
    return [info['roi']] + [regions[name] for name in ('outer_left', 'bridge', 'outer_right')]


class ContextImage:
    """A cached part of an original image that answers crop() in original pixel coordinates."""

    def __init__(self, pixels, offset, width, height):
        self.image, self.offset, self.width, self.height = Image.fromarray(pixels), offset, width, height

    def crop(self, box):
        x, y = self.offset
        return self.image.crop((box[0] - x, box[1] - y, box[2] - x, box[3] - y))


def roi_crop(image, info, size=224):
    """Same crop as image_transforms.matched_views(...)['roi_crop'] without building the other views."""
    x0, y0, x1, y1 = info['roi']
    sx, sy = image.width / size, image.height / size
    return np.asarray(image.crop((x0 * sx, y0 * sy, x1 * sx, y1 * sy)).resize((size, size), Image.Resampling.BILINEAR))


def prepare_sources(config, rows):
    """Decode each training original once and keep only the pixels that augmentation can reach."""
    from concurrent.futures import ProcessPoolExecutor
    root = Path(config['augmentation_source_cache'])
    identity = dict(view_metadata_sha256=sha256(Path(config['view_cache']) / 'metadata.json'), full_size=FULL_SIZE,
                    shift=aug.SHIFT, scale=list(aug.SCALE), version=1)
    if (root / 'ready.json').exists():
        if json.loads((root / 'ready.json').read_text()) != identity:
            raise ValueError('Augmentation source cache changed')
        return root
    (root / 'context').mkdir(parents=True, exist_ok=True)
    train = [i for i, r in enumerate(rows) if r['split'] == 'train']
    full = np.lib.format.open_memmap(root / 'full.npy', mode='w+', dtype=np.uint8, shape=(len(rows), FULL_SIZE, FULL_SIZE, 3))
    offsets = {}
    with ProcessPoolExecutor(max_workers=config.get('workers', 10)) as pool:
        for index, small, offset in pool.map(_prepare_one, [(i, rows[i], str(root)) for i in train], chunksize=16):
            full[index] = small
            if offset is not None:
                offsets[index] = offset
    full.flush()
    write_json(root / 'offsets.json', {str(k): v for k, v in offsets.items()})
    write_json(root / 'ready.json', identity)
    return root


def _prepare_one(job):
    index, row, root = job
    image = Image.open(row['path']).convert('RGB')
    if sha256(row['path']) != row['image_sha256']:
        raise ValueError('Image file changed')
    small = np.asarray(image.resize((FULL_SIZE, FULL_SIZE), Image.Resampling.BILINEAR))
    offset = None
    if row['geometry'] is not None:
        sx, sy = image.width / 224, image.height / 224
        x0, y0, x1, y1 = context_box(row['geometry'])
        box = [max(0, int(np.floor(x0 * sx))), max(0, int(np.floor(y0 * sy))),
               min(image.width, int(np.ceil(x1 * sx))), min(image.height, int(np.ceil(y1 * sy)))]
        np.save(Path(root) / 'context' / f'{index}.npy', np.asarray(image.crop(tuple(box))))
        offset = [box[0], box[1], image.width, image.height]
    return index, small, offset


def sample_rng(config, epoch, index):
    return np.random.default_rng([config['seed'], epoch, index])


class AugmentedTrain(Dataset):
    """Rebuild one model's training input from the original image with a sampled jitter and blur."""

    def __init__(self, config, rows, indices, source):
        self.config, self.rows, self.indices, self.epoch = config, rows, indices, 0
        self.source = Path(source)
        self.offsets = json.loads((self.source / 'offsets.json').read_text())
        self.full = None

    def original(self, index):
        """A context crop at full resolution when the sample has landmarks, else the 480 px whole image."""
        if self.full is None:
            self.full = np.load(self.source / 'full.npy', mmap_mode='r')
        if str(index) in self.offsets:
            x, y, width, height = self.offsets[str(index)]
            return ContextImage(np.load(self.source / 'context' / f'{index}.npy'), (x, y), width, height)
        return Image.fromarray(np.asarray(self.full[index]))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        row = self.rows[index]
        sample = aug.draw(sample_rng(self.config, self.epoch, index))
        if not self.config.get('augment', True):
            # Same loader without the new augmentation, for runs that change only the crop source.
            sample.update(dx=0., dy=0., scale=1., blur=False)
        model = self.config['model']
        if model == 'detr':
            return self.detr_item(Image.fromarray(np.asarray(self.full_image(index))), row, sample, index)
        image = self.original(index)
        # A jitter that shrinks the eye distance below YuNet's 12 px limit keeps the original regions.
        info = aug.jitter_geometry(row['geometry'], sample) or row['geometry']
        crop = roi_crop(image, info) if info is not None else np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR))
        crop = aug.motion_blur(crop, sample)
        if model == 'mobilenet':
            return dict(image=crop.transpose(2, 0, 1).copy(), label=int(row['label']), index=index)
        if model == 'dino':
            parts, quality, valid, _ = local_views(image, info, 224, 112)
            parts = np.stack([aug.motion_blur(p.transpose(1, 2, 0), sample).transpose(2, 0, 1) for p in parts])
            return dict(image=crop.transpose(2, 0, 1).copy(), parts=parts * valid[:, None, None, None].astype(np.uint8),
                        valid=valid, label=int(row['label']), index=index)
        raise ValueError(model)

    def full_image(self, index):
        if self.full is None:
            self.full = np.load(self.source / 'full.npy', mmap_mode='r')
        return self.full[index]

    def detr_item(self, image, row, sample, index):
        size = self.config['image_size']
        # The DETR input is the whole image, so the jittered window is the whole image moved and scaled.
        window = aug.jitter_box([0, 0, image.width, image.height], sample)
        canvas = Image.new('RGB', (round(window[2] - window[0]), round(window[3] - window[1])), tuple(MEAN_RGB.tolist()))
        canvas.paste(image, (round(-window[0]), round(-window[1])))
        content = [max(0, -window[0]), max(0, -window[1]), min(canvas.width, image.width - window[0]), min(canvas.height, image.height - window[1])]
        rgb, t = letterbox(canvas, size)
        rgb = aug.motion_blur(rgb, sample, reference_width=round(canvas.width * t['scale_x']))
        mask = np.zeros((size, size), np.uint8)
        x0, y0 = round(content[0] * t['scale_x']) + t['left'], round(content[1] * t['scale_y']) + t['top']
        x1, y1 = round(content[2] * t['scale_x']) + t['left'], round(content[3] * t['scale_y']) + t['top']
        mask[y0:y1, x0:x1] = 1
        box = np.zeros(4, np.float32)
        if row['geometry'] is not None:
            _, small = letterbox(image, 224)
            roi = original_box(row['geometry']['roi'], small)
            if roi is not None:
                bx0, by0 = (roi[0] - window[0]) * t['scale_x'] + t['left'], (roi[1] - window[1]) * t['scale_y'] + t['top']
                bx1, by1 = (roi[2] - window[0]) * t['scale_x'] + t['left'], (roi[3] - window[1]) * t['scale_y'] + t['top']
                bx0, by0, bx1, by1 = np.clip([bx0, by0, bx1, by1], 0, size)
                if bx1 - bx0 > 1 and by1 - by0 > 1:
                    box[:] = [(bx0 + bx1) / 2 / size, (by0 + by1) / 2 / size, (bx1 - bx0) / size, (by1 - by0) / size]
        return dict(image=rgb.transpose(2, 0, 1).copy(), mask=mask, box=box, label=int(row['label']), index=index)


def norms(network, run, epoch):
    append_jsonl(run / 'weight_norms.jsonl', dict(epoch=epoch, layers={n: float(p.detach().float().norm())
                 for n, p in network.named_parameters() if p.requires_grad}))


class Trainer:
    """Model-specific pieces; the loop, selection and records are shared."""

    def __init__(self, config, rows):
        self.config, self.rows = config, rows
        self.labels = torch.tensor([int(r['label']) for r in rows], device='cuda')
        self.splits = {s: torch.tensor([i for i, r in enumerate(rows) if r['split'] == s], device='cuda')
                       for s in ['train', 'validation', 'test']}
        model = config['model']
        if model == 'mobilenet':
            from camera_glasses.training.mobilenet import model as mobilenet, normalize
            self.network, self.normalize = mobilenet().cuda(), normalize
            self.cached = torch.from_numpy(np.load(Path(config['view_cache']) / 'roi_crop.npy')).cuda()
            self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config['epochs'])
            self.scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
        elif model == 'dino':
            from camera_glasses.models.part_prototypes import TeacherForInference
            from camera_glasses.models.stable_region_heads import create_head
            self.network = TeacherForInference(config).cuda()
            self.network.head = create_head(config['head_kind']).cuda()
            self.network.encoder.eval()
            saved = torch.load(config['teacher_cache'], map_location='cpu', weights_only=True)
            self.cached = saved['tokens'].cuda()
            self.valid = torch.from_numpy(np.load(Path(config['part_cache']) / 'valid.npy')).cuda()
            self.optimizer = torch.optim.AdamW(self.network.head.parameters(), lr=config['lr_head'], weight_decay=.01)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, config['epochs'])
        else:
            from camera_glasses.models.glasses_detr import build_model
            self.network = build_model(config).cuda()
            root = Path(config['prepared_cache'])
            self.pixels = np.load(root / 'pixels.npy', mmap_mode='r')
            self.masks = np.load(root / 'masks.npy', mmap_mode='r')
            groups = [dict(params=[p for n, p in self.network.named_parameters() if p.requires_grad and ('backbone' in n) == backbone],
                           lr=config['lr_backbone'] if backbone else config['lr']) for backbone in [False, True]]
            self.optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=6, gamma=.1)

    def trainable(self):
        return self.network.head if self.config['model'] == 'dino' else self.network

    def step(self, batch):
        config, model = self.config, self.config['model']
        label = batch['label'].cuda()
        self.optimizer.zero_grad(set_to_none=True)
        if model == 'mobilenet':
            with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
                loss = F.cross_entropy(self.network(self.normalize(batch['image'].cuda())), label)
            self.scaler.scale(loss).backward(); self.scaler.step(self.optimizer); self.scaler.update()
        elif model == 'dino':
            self.network.head.train()
            images, parts = batch['image'].cuda(), batch['parts'].cuda()
            with torch.no_grad():
                b = len(images)
                tokens = torch.cat([self.network.encode(images)[:, None],
                                    self.network.encode(parts.reshape(b * 3, 3, 112, 112)).reshape(b, 3, 16, 384)], 1)
            loss = F.cross_entropy(self.network.head(tokens, batch['valid'].cuda()), label)
            loss.backward(); self.optimizer.step()
        else:
            pixels, mask, box = batch['image'].cuda(), batch['mask'].cuda(), batch['box'].cuda()
            keep = box[:, 2] > 0
            if not keep.any():
                return None
            pixels, mask, box, label = pixels[keep], mask[keep], box[keep], label[keep]
            flip = torch.rand(len(pixels), device='cuda') < .5
            pixels[flip] = pixels[flip].flip(-1); mask[flip] = mask[flip].flip(-1); box[flip, 0] = 1 - box[flip, 0]
            from camera_glasses.models.glasses_detr import normalized
            targets = [dict(class_labels=label[j:j+1], boxes=box[j:j+1]) for j in range(len(label))]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = self.network(pixel_values=normalized(pixels), pixel_mask=mask.long(), labels=targets).loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(self.network.parameters(), .1); self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def logits(self, ids):
        model, size = self.config['model'], self.config['eval_batch_size']
        out = []
        self.trainable().eval()
        for batch in ids.split(size):
            if model == 'mobilenet':
                out.append(self.network(self.normalize(self.cached[batch])).float())
            elif model == 'dino':
                out.append(self.network.head(self.cached[batch].float(), self.valid[batch]).float())
            else:
                from camera_glasses.models.glasses_detr import image_scores, normalized
                index = batch.cpu().numpy()
                pixels = torch.from_numpy(np.stack([self.pixels[i] for i in index])).cuda()
                mask = torch.from_numpy(np.stack([self.masks[i] for i in index]).astype(np.int64)).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = self.network(pixel_values=normalized(pixels), pixel_mask=mask)
                # The two-class logits of the most confident query; their softmax is the deployed score.
                out.append(image_scores(result.logits, result.pred_boxes)[1].float())
        return torch.cat(out)

    def evaluate(self, split):
        ids = self.splits[split]
        logits = self.logits(ids)
        probability = logits.softmax(1)[:, 1]
        prediction = (probability >= .5).long()
        loss = F.cross_entropy(logits, self.labels[ids]).item()
        return metrics(self.labels[ids].tolist(), prediction.tolist(), loss), probability.tolist(), prediction.tolist()


def train(config, run):
    seed = config['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    metadata = json.loads((Path(config['view_cache']) / 'metadata.json').read_text())
    if metadata['source_manifest_sha256'] != config['dataset_manifest_sha256']:
        raise ValueError('Dataset changed')
    rows = metadata['rows']
    record = provenance(config)
    record.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    write_json(run / 'provenance.json', record)
    (run / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    write_json(run / 'data-audit.json', dict(audit=metadata['audit'], source_manifest_sha256=metadata['source_manifest_sha256'],
               test_used_for_selection=False, augmentation_applies_to='train split only'))
    trainer = Trainer(config, rows)
    network = trainer.trainable()
    write_json(run / 'model.json', dict(model=config['model'], parameters=sum(p.numel() for p in trainer.network.parameters()),
               trainable_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad)))
    train_ids = [i for i, r in enumerate(rows) if r['split'] == 'train']
    print('preparing augmentation sources', flush=True)
    source = prepare_sources(config, rows)
    dataset = AugmentedTrain(config, rows, train_ids, source)
    best, best_epoch, state, step = None, None, None, 0
    norms(network, run, 0)
    for epoch in range(1, config['epochs'] + 1):
        started = time.time()
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(seed * 1000 + epoch)
        batches = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, generator=generator,
                             num_workers=config.get('workers', 12), pin_memory=True, drop_last=False)
        running, seen = 0., 0
        for batch in batches:
            loss = trainer.step(batch)
            if loss is None:
                continue
            step += 1; running += loss * len(batch['label']); seen += len(batch['label'])
            append_jsonl(run / 'steps.jsonl', dict(epoch=epoch, step=step, loss=loss, lr=trainer.optimizer.param_groups[0]['lr']))
        trainer.scheduler.step()
        for split in ['train', 'validation']:
            result, _, _ = trainer.evaluate(split)
            append_jsonl(run / 'metrics.jsonl', dict(epoch=epoch, step=step, split=split, augmented_train_loss=running / max(seen, 1), **result))
            if split == 'validation':
                key = (result['macro_f1'], -result['false_positive_rate'], -result['loss'])
                if best is None or key > best:
                    best, best_epoch = key, epoch
                    state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
                print(f"{config['model']} s{seed} epoch={epoch} val_f1={result['macro_f1']:.4f} fpr={result['false_positive_rate']:.4f} "
                      f"recall={result['camera_recall']:.4f} seconds={time.time()-started:.1f}", flush=True)
        norms(network, run, epoch)
    network.load_state_dict(state)
    torch.save(dict(model=state, config=config, best_epoch=best_epoch), run / 'checkpoint.pt')
    final = {}
    for split in ['train', 'validation', 'test']:
        result, probabilities, predictions = trainer.evaluate(split)
        final[split] = result
        write_json(run / f'{split}-final.json', result)
        plot_confusion(result, run / f'{split}-confusion.png')
        for index, probability, prediction in zip(trainer.splits[split].tolist(), probabilities, predictions):
            row = rows[index]
            append_jsonl(run / f'{split}-predictions.jsonl', dict(sample_id=row['sample_id'], product_id=row['product_id'],
                         truth=int(row['label']), prediction=prediction, camera_probability=probability))
    append_jsonl(run / 'metrics.jsonl', dict(epoch=best_epoch, step=step, split='test', evaluation='final_selected_checkpoint', **final['test']))
    write_json(run / 'summary.json', dict(best_epoch=best_epoch, threshold=.5, final=final,
               selection='validation macro-F1; ties: lower FPR, then lower loss', checkpoint_sha256=sha256(run / 'checkpoint.pt'),
               augmentation=dict(crop_shift=aug.SHIFT, crop_scale=aug.SCALE, blur_probability=aug.BLUR_PROBABILITY,
                                 blur_fraction=aug.BLUR_FRACTION, source="대필's YOLOE + MobileCLIP training recipe"),
               jetson_validation='pending'))
    plot_history(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--runs', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.runs); root.mkdir(parents=True, exist_ok=False)
    for seed in config['seeds']:
        run = root / f"{config['model']}-s{seed}"; run.mkdir()
        settings = dict(config, seed=seed)
        write_json(run / 'config.json', settings)
        write_json(run / 'status.json', dict(state='running', started_at=now()))
        started = time.time()
        try:
            train(settings, run)
            write_json(run / 'status.json', dict(state='completed', finished_at=now(), elapsed_seconds=time.time() - started))
            from tools.experiments.validate_run import validate
            write_json(run / 'record-validation.json', validate(run))
        except BaseException:
            write_json(run / 'status.json', dict(state='failed', finished_at=now(), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
