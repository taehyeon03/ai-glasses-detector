"""Rebuild every training input from the YOLOE glasses box instead of the YuNet landmarks.

Why: experiments/glasses_box_crop showed that the existing models lose recall when only the
deployment crop changes to YOLOE. Those models had learned the YuNet regions. Here the same
YOLOE-derived regions are used for training, validation, test and deployment.

Rule: the YOLOE box becomes two synthetic eye points with the train-split ratios in
yoloe-eye-calibration-train.json (hw/yoloe_glasses_crop.synthetic_eyes). The usual geometry code
then builds the ROI and the parts. A frame without a YOLOE box gets no geometry, as a YuNet miss did.

Outputs, in the same formats as the YuNet caches:
  VIEW_OUT/metadata.json, roi_crop.npy       MobileNet input and DINO global view
  PART_OUT/metadata.json, parts.npy, quality.npy, valid.npy
  TOKENS_OUT                                 frozen DINOv2-S tokens (N, 4, 16, 384)
  DETR_OUT/pixels.npy, masks.npy (links), boxes.npy   DETR weak box targets
Usage: python -m camera_glasses.data.yoloe_geometry_views --config JSON
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from camera_glasses.data.image_transforms import geometry as landmark_geometry, local_views, matched_views
from camera_glasses.experiments.records import sha256, write_json


def yoloe_geometry(entry, calibration, size=224):
    from hw.yoloe_glasses_crop import synthetic_eyes
    if entry['box'] is None:
        return None
    width, height = entry['size']
    eyes, distance = synthetic_eyes(entry['box'], calibration)
    sx, sy = size / width, size / height
    eyes = eyes * [sx, sy]
    d = distance * sx
    center = eyes.mean(0)
    nose = center + [0, .55 * d]
    mouth = [center + [-.4 * d, 1.1 * d], center + [.4 * d, 1.1 * d]]
    face = [center[0] - d, center[1] - .8 * d, 2 * d, 2.4 * d, *eyes[0], *eyes[1], *nose, *mouth[0], *mouth[1], entry['confidence']]
    return landmark_geometry([float(v) for v in face], size)


def build_one(job):
    index, path, info = job
    image = Image.open(path).convert('RGB')
    crop = matched_views(image, info, 224)['roi_crop']
    parts, quality, valid, _ = local_views(image, info, 224, 112)
    return index, crop.transpose(2, 0, 1), parts, quality, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    source = json.loads((Path(config['yunet_view_cache']) / 'metadata.json').read_text())
    boxes = json.loads((Path(config['yoloe_boxes'])).read_text())
    calibration = json.loads(Path(config['calibration']).read_text())
    rows = source['rows']
    view, part, detr = Path(config['view_cache']), Path(config['part_cache']), Path(config['prepared_cache'])
    for folder in (view, part, detr):
        folder.mkdir(parents=True, exist_ok=False)
    new_rows = []
    for index, row in enumerate(rows):
        info = yoloe_geometry(boxes[str(index)], calibration)
        new_rows.append(dict(row, geometry=info, geometry_source='yoloe_synthetic_eyes', yoloe_box=boxes[str(index)]['box']))
    metadata = {k: v for k, v in source.items() if k not in ('rows', 'view_sha256')}
    metadata.update(rows=new_rows, geometry_source='YOLOE-26n-seg box with train-split eye calibration',
                    yoloe_boxes_sha256=sha256(config['yoloe_boxes']), calibration_sha256=sha256(config['calibration']),
                    yoloe_missing={s: sum(r['geometry'] is None for r in new_rows if r['split'] == s) for s in ('train', 'validation', 'test')})
    write_json(view / 'metadata.json', metadata)
    write_json(part / 'metadata.json', dict(source_view_metadata_sha256=sha256(view / 'metadata.json'), parts=['outer_left', 'bridge', 'outer_right']))
    crops = np.lib.format.open_memmap(view / 'roi_crop.npy', mode='w+', dtype=np.uint8, shape=(len(rows), 3, 224, 224))
    parts = np.lib.format.open_memmap(part / 'parts.npy', mode='w+', dtype=np.uint8, shape=(len(rows), 3, 3, 112, 112))
    quality = np.zeros((len(rows), 3, 4), np.float32)
    valid = np.zeros((len(rows), 3), np.float32)
    jobs = [(i, r['path'], r['geometry']) for i, r in enumerate(new_rows)]
    with ProcessPoolExecutor(max_workers=config.get('workers', 8)) as pool:
        for count, (index, crop, part_views, part_quality, part_valid) in enumerate(pool.map(build_one, jobs, chunksize=16)):
            crops[index], parts[index], quality[index], valid[index] = crop, part_views, part_quality, part_valid
            if count % 1000 == 0:
                print(f'views {count}/{len(rows)}', flush=True)
    crops.flush(); parts.flush()
    np.save(part / 'quality.npy', quality); np.save(part / 'valid.npy', valid)
    # DETR: the full-image pixels do not change; only the weak box target follows the YOLOE geometry.
    old = Path(config['yunet_prepared_cache'])
    for name in ('pixels.npy', 'masks.npy'):
        (detr / name).symlink_to(old / name)
    targets = np.zeros((len(rows), 4), np.float32)
    for index, row in enumerate(new_rows):
        if row['geometry'] is not None:
            # All originals are square 1024 px, so the 224 letterbox and the 320 letterbox have no padding.
            x0, y0, x1, y1 = [v / 224 for v in row['geometry']['roi']]
            targets[index] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
    np.save(detr / 'boxes.npy', targets)
    write_json(detr / 'ready.json', dict(metadata_sha256=sha256(view / 'metadata.json'), size=320, version=1, box_source='yoloe'))
    # Frozen DINOv2-S tokens for the DINO head, with the same encoder and pooling as the YuNet cache.
    import torch
    from camera_glasses.models.part_prototypes import TeacherForInference
    teacher = TeacherForInference(dict(teacher_dir=config['teacher_dir'])).cuda().eval()
    tokens = torch.empty((len(rows), 4, 16, 384), dtype=torch.float32)
    crops = np.load(view / 'roi_crop.npy', mmap_mode='r'); parts = np.load(part / 'parts.npy', mmap_mode='r')
    with torch.no_grad():
        for begin in range(0, len(rows), 64):
            end = min(begin + 64, len(rows)); n = end - begin
            first = teacher.encode(torch.from_numpy(np.array(crops[begin:end])).cuda())[:, None]
            local = teacher.encode(torch.from_numpy(np.array(parts[begin:end])).cuda().reshape(n * 3, 3, 112, 112)).reshape(n, 3, 16, 384)
            tokens[begin:end] = torch.cat([first, local], 1).cpu().float()
    identity = dict(metadata_sha256=sha256(view / 'metadata.json'), parts_metadata_sha256=sha256(part / 'metadata.json'),
                    weights_sha256=sha256(Path(config['teacher_dir']) / 'model.safetensors'), input_sizes=[224, 112], grid=4,
                    feature_dtype='float32', geometry_source='yoloe')
    torch.save(dict(tokens=tokens, identity=identity, teacher_parameters=sum(p.numel() for p in teacher.encoder.parameters())),
               config['teacher_cache'])
    print('done', metadata['yoloe_missing'], flush=True)


if __name__ == '__main__':
    main()
