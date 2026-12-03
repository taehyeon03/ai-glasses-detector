"""Test source-level aperture candidates with matched controls and fixed crops."""
import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from camera_glasses.data.aspect_ratio import letterbox, original_box, views
from camera_glasses.data.image_transforms import PARTS, add_bridge_region
from camera_glasses.evaluation.lens_interventions import (
    coverage_profile, intervene, matched_controls, square_box, transplant)
from camera_glasses.evaluation.video import git_state
from camera_glasses.experiments.records import sha256, write_json
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.stable_region_heads import create_head
from camera_glasses.training.input_regions import now


def prepare(rgb, geometry, transform):
    prepared, _ = views(Image.fromarray(rgb), geometry, transform, 224, 112, True)
    if prepared is None or not prepared['valid'].sum():
        raise ValueError('No active local views')
    return prepared['parts'][0], prepared['valid']


@torch.no_grad()
def encode(teacher, arrays, batch_size):
    flat = np.stack(arrays).reshape(-1, 3, 112, 112)
    result = []
    for start in range(0, len(flat), batch_size):
        batch = flat[start:start + batch_size]
        n = len(batch)
        if n < batch_size:
            batch = np.concatenate([batch, np.repeat(batch[:1], batch_size - n, 0)])
        result.append(teacher.encode(torch.from_numpy(batch).cuda())[:n])
    local = torch.cat(result).reshape(len(arrays), 3, 16, 384)
    # All analyzed samples have valid local inputs. Both frozen heads mask out
    # the global view in this case; zero here is algebraically immaterial.
    return torch.cat([torch.zeros((len(arrays), 1, 16, 384), device='cuda'), local], 1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'status.json', dict(state='running', started_at=now()))
    try:
        torch.set_num_threads(4); cv2.setNumThreads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        manifest = json.loads(Path(config['reference_manifest']).read_text())
        from camera_glasses.data.source_permissions import assert_picture_manifest
        assert_picture_manifest(manifest)
        review = Path(config['review_root'])
        if sha256(review / 'annotations.jsonl') != manifest['source_annotation_sha256']:
            raise ValueError('User annotation snapshot changed')
        if sha256(review / 'metadata.json') != manifest['source_metadata_sha256']:
            raise ValueError('Source metadata changed')
        metadata = {m['sample_id']: m for m in json.loads((review / 'metadata.json').read_text())['rows']}
        teacher = TeacherForInference(config).cuda().eval().requires_grad_(False)
        heads, hashes = {}, {}
        for kind in config['models']:
            for seed in config['seeds']:
                folder = Path(config['baseline_runs']) / f'anatomical-s{seed}' if kind == 'max_prototype' else Path(config['follow_runs']) / f'anatomical__mean_linear-s{seed}'
                path = folder / 'checkpoint.pt'
                head = create_head(kind).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
                heads[kind, seed, 'trained'] = head
                hashes[f'{kind}-s{seed}'] = sha256(path)
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(seed + 10000)
                    heads[kind, seed, 'random_head'] = create_head(kind).cuda().eval().requires_grad_(False)
        provenance = dict(config=config, config_sha256=sha256(args.config),
                          manifest_sha256=sha256(config['reference_manifest']),
                          command=sys.argv, started_at=now(), python=platform.python_version(),
                          torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
                          device=torch.cuda.get_device_name(), head_sha256=hashes,
                          encoder_sha256=sha256(Path(config['teacher_dir']) / 'model.safetensors'),
                          global_view='masked out when local views are valid', **git_state())
        write_json(root / 'provenance.json', provenance)
        write_json(root / 'config.json', config)
        designs, effects, skipped = [], [], []
        with (root / 'predictions.jsonl').open('x') as predictions:
            for record in manifest['records']:
                sid = record['sample_id']; meta = metadata[sid]
                if meta['geometry'] is None:
                    skipped.append(dict(sample_id=sid, reason='geometry_missing')); continue
                rgb = np.asarray(Image.open(meta['path']).convert('RGB'))
                if hashlib.sha256(rgb.tobytes()).hexdigest() != record['rgb_sha256']:
                    raise ValueError('Source RGB changed')
                _, transform = letterbox(Image.fromarray(rgb), 224)
                geometry = meta['geometry']
                baseline, valid = prepare(rgb, geometry, transform)
                crops = [original_box(add_bridge_region(geometry, 224)['regions'][name], transform) for name in PARTS]
                side = max(max(math.ceil(b[2]) - math.floor(b[0]), math.ceil(b[3]) - math.floor(b[1])) for b in record['boxes'])
                boxes = [square_box(b, side, rgb.shape[1], rgb.shape[0]) for b in record['boxes']]
                design = dict(record, side=side, boxes=boxes, crops=crops, controls=[], active_local_views=valid.tolist())
                specs = [dict(name='original', operator='none'), dict(name='identity', operator='none')]
                inputs = [baseline, baseline.copy()]
                changed = [0, 0]
                control_groups = []
                for index, box in enumerate(boxes):
                    try:
                        random, texture, audit = matched_controls(rgb, box, boxes, crops,
                            f'{sid}:{index}', config['control_count'], config['coverage_tolerance'])
                    except ValueError as error:
                        random, texture, audit = [], [], dict(state='insufficient_controls', reason=str(error), target_profile=coverage_profile(box, crops).tolist())
                    design['controls'].append(dict(candidate=index, random=random, texture=texture, **audit))
                    control_groups.append((random, texture))
                for operator in config['operators']:
                    tasks = [(dict(name='joint', operator=operator), boxes)]
                    for index, box in enumerate(boxes):
                        tasks.append((dict(name=f'candidate_{index}', operator=operator, candidate=index), [box]))
                        for group, control_boxes in zip(['random', 'texture'], control_groups[index]):
                            tasks.extend((dict(name=f'{group}_{index}_{j}', operator=operator, candidate=index), [control]) for j, control in enumerate(control_boxes))
                    for spec, targets in tasks:
                        altered = intervene(rgb, targets, operator, f'{sid}:{operator}')
                        # Geometry is frozen and every crop is reconstructed from
                        # the same intervened original. No unmasked duplicate view.
                        parts, new_valid = prepare(altered, geometry, transform)
                        if not np.array_equal(valid, new_valid):
                            raise ValueError('Intervention changed crop validity')
                        inputs.append(parts); specs.append(spec)
                        changed.append(int(np.count_nonzero(parts != baseline)))
                if len(boxes) == 2:
                    a, b = boxes
                    moved = [transplant(rgb, a, b), transplant(rgb, b, a)]
                    swap = moved[0].copy()
                    swap[b[1]:b[3], b[0]:b[2]] = rgb[a[1]:a[3], a[0]:a[2]]
                    for name, altered in zip(['replace_0_with_1', 'replace_1_with_0', 'swap'], moved + [swap]):
                        parts, _ = prepare(altered, geometry, transform)
                        inputs.append(parts); specs.append(dict(name=name, operator='transplant'))
                        changed.append(int(np.count_nonzero(parts != baseline)))
                tokens = encode(teacher, inputs, config['encoder_batch_size'])
                valid_t = torch.from_numpy(valid).cuda().expand(len(inputs), -1)
                for (kind, seed, head_state), head in heads.items():
                    logits = head(tokens, valid_t)
                    if not torch.isfinite(logits).all():
                        raise ValueError('Non-finite classifier logits')
                    if float((logits[0] - logits[1]).abs().max()) > 1e-6:
                        raise ValueError('Identity intervention changed classifier output')
                    probability = logits.softmax(1)[:, 1].cpu().numpy()
                    margin = (logits[:, 1] - logits[:, 0]).cpu().numpy()
                    values = {}
                    for i, spec in enumerate(specs):
                        row = dict(sample_id=sid, case_id=record['case_id'], view=record['view'],
                                   time=record['time'], kind=kind, seed=seed, head_state=head_state,
                                   name=spec['name'], operator=spec['operator'],
                                   probability=float(probability[i]), margin=float(margin[i]),
                                   changed_local_channel_values=changed[i])
                        predictions.write(json.dumps(row) + '\n')
                        values[spec['operator'], spec['name']] = row
                    for operator in config['operators']:
                        candidate_effects = []
                        for index in range(len(boxes)):
                            target = values[operator, f'candidate_{index}']
                            random, texture = control_groups[index]
                            candidate_effects.append(dict(candidate=index,
                                probability_drop=float(probability[0] - target['probability']),
                                margin_drop=float(margin[0] - target['margin']),
                                texture_excess_probability_drop=float(np.mean([values[operator, f'texture_{index}_{j}']['probability'] for j in range(len(texture))]) - target['probability']) if texture else None,
                                random_excess_probability_drop=float(np.mean([values[operator, f'random_{index}_{j}']['probability'] for j in range(len(random))]) - target['probability']) if random else None,
                                changed_local_channel_values=target['changed_local_channel_values']))
                        effects.append(dict(sample_id=sid, case_id=record['case_id'], view=record['view'],
                            kind=kind, seed=seed, head_state=head_state, operator=operator,
                            reference_camera_index=record['reference_camera_index'],
                            physical_identity_confirmed=False, baseline_probability=float(probability[0]),
                            joint_probability_drop=float(probability[0] - values[operator, 'joint']['probability']),
                            joint_changed_local_channel_values=values[operator, 'joint']['changed_local_channel_values'],
                            candidates=candidate_effects))
                designs.append(design)
                write_json(root / 'effects.json', dict(rows=effects, skipped=skipped))
                write_json(root / 'design.json', dict(records=designs))
                print(f"Completed {record['index']:02d}: {record['case_id']} ({len(inputs)} variants)", flush=True)
        write_json(root / 'status.json', dict(state='completed', finished_at=now(),
                   n_analyzed=len(designs), n_skipped=len(skipped), physical_camera_identity_verified=False))
    except BaseException as error:
        write_json(root / 'status.json', dict(state='failed', finished_at=now(),
                   error_type=type(error).__name__, error=str(error))); raise


if __name__ == '__main__':
    main()
