"""Extract frozen appearance interventions for product-held-out validation."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys

import cv2
import numpy as np
import torch

from camera_glasses.experiments.records import provenance, sha256, write_json
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.training.input_regions import now
from tools.evaluation.owned_appearance import apply_transform

OPERATORS = ('original', 'identity', 'grayscale', 'blur_sigma1', 'blur_sigma3', 'block_shuffle', 'tile_rotate')


def rotate_tiles(chw):
    image = chw.transpose(1, 2, 0)
    tiles = image.reshape(4, 28, 4, 28, 3).transpose(0, 2, 1, 3, 4)
    rotated = tiles[:, :, ::-1, ::-1, :]
    return np.ascontiguousarray(rotated.transpose(0, 2, 1, 3, 4).reshape(112, 112, 3).transpose(2, 0, 1))


def validate_feature_run(root, summary, provenance):
    root = Path(root)
    config = json.loads((root / 'config.json').read_text())
    if config != provenance['config'] or summary['feature_sha256'] != sha256(root / 'appearance-means.pt'):
        raise ValueError('Config or extracted features changed')
    for name, digest in provenance['source_sha256'].items():
        if sha256(root / 'source-snapshot' / name) != digest:
            raise ValueError('Source snapshot changed')
    if sha256(config['teacher_cache']) != provenance['teacher_cache_sha256'] or sha256(config['parts_path']) != provenance['parts_sha256']:
        raise ValueError('Source arrays changed')
    if sha256(config['valid_path']) != provenance['valid_sha256']:
        raise ValueError('Validity mask changed')
    prior = json.loads((Path(config['training_run']) / 'provenance.json').read_text())
    if sha256(config['metadata_path']) != prior['metadata_sha256']:
        raise ValueError('Source metadata changed')
    rows = json.loads(Path(config['metadata_path']).read_text())['rows']
    valid = np.load(config['valid_path'])
    split = config.get('evaluation_split', 'validation')
    indices = [i for i, r in enumerate(rows) if r['split'] == split and bool(valid[i].all())]
    samples = json.loads((root / 'samples.json').read_text())
    expected = [dict(rows[i], original_index=i) for i in indices]
    if samples['rows'] != expected:
        raise ValueError('Feature sample coverage changed')
    extracted = torch.load(root / 'appearance-means.pt', map_location='cpu', weights_only=True)
    if extracted['sample_ids'] != [r['sample_id'] for r in expected] or extracted['operators'] != config['operators']:
        raise ValueError('Feature identities changed')
    means = extracted['means']
    if means.shape != (len(indices), len(config['operators']), 3, 384) or not torch.isfinite(means).all():
        raise ValueError('Invalid feature tensor')
    identity_error = float((means[:, 0] - means[:, 1]).abs().max())
    reference = torch.load(config['teacher_cache'], map_location='cpu', weights_only=True)['tokens'][indices, 1:].mean(2)
    cache_error = float((means[:, 0] - reference).abs().max())
    if identity_error > config['identity_tolerance'] or cache_error > config['cache_tolerance']:
        raise ValueError('Feature parity failed')
    if abs(identity_error - summary['identity_max_error']) > 1e-9 or abs(cache_error - summary['reference_cache_max_error']) > 1e-9:
        raise ValueError('Parity summary does not reproduce')
    if summary['official_test_evaluations'] != int(split == 'test') or summary['training_performed'] or summary['physical_component_claim_supported']:
        raise ValueError('Unsupported test, training or component claim')
    return dict(valid=True, evaluation_split=split, images=len(indices),
        requested_images=sum(r['split'] == split for r in rows), geometry_excluded=sum(r['split'] == split for r in rows) - len(indices),
        identity_max_error=identity_error, reference_cache_max_error=cache_error,
        training_epochs=0, physical_component_claim_supported=False)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    training = Path(args.training_run)
    config = json.loads((training / 'config.json').read_text())
    config.update(method='product_disjoint_appearance', training_run=str(training),
        parts_path='/mnt/data/ai-glasses-research/part-views-v1/parts.npy',
        teacher_dir='/home/kth/.cache/huggingface/hub/models--facebook--dinov2-small/snapshots/ed25f3a31f01632728cabb09d1542f84ab7b0056',
        operators=list(OPERATORS), encoder_batch_size=64, identity_tolerance=1e-6, cache_tolerance=1e-4,
        evaluation_split=args.split, primary_family_size=12 if args.split == 'test' else config['primary_family_size'])
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'status.json', dict(state='running', started_at=now()))
    try:
        torch.set_num_threads(2); cv2.setNumThreads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        meta = json.loads(Path(config['metadata_path']).read_text())
        prior = json.loads((training / 'provenance.json').read_text())
        if sha256(config['metadata_path']) != prior['metadata_sha256'] or sha256(config['valid_path']) != prior['valid_sha256']:
            raise ValueError('Training input identity changed')
        if sha256(Path(config['teacher_dir']) / 'model.safetensors') != config['encoder_sha256']:
            raise ValueError('Encoder changed')
        rows = meta['rows']; valid = np.load(config['valid_path'])
        indices = [i for i, r in enumerate(rows) if r['split'] == args.split and bool(valid[i].all())]
        saved = torch.load(config['teacher_cache'], map_location='cpu', weights_only=True)
        if saved['identity']['metadata_sha256'] != sha256(config['metadata_path']):
            raise ValueError('Cache metadata changed')
        reference = saved['tokens'][indices, 1:].mean(2); del saved
        parts = np.load(config['parts_path'], mmap_mode='r')
        if parts.shape != (len(rows), 3, 3, 112, 112):
            raise ValueError('Parts array shape changed')
        means = torch.empty((len(indices), len(OPERATORS), 3, 384), dtype=torch.float32)
        teacher = TeacherForInference(config).cuda().eval().requires_grad_(False)
        sources = ['tools/evaluation/product_disjoint_appearance.py', 'tools/evaluation/owned_appearance.py',
                   'camera_glasses/models/part_prototypes.py', 'camera_glasses/training/mobilenet.py']
        for path in sources:
            target = root / 'source-snapshot' / path
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
        write_json(root / 'config.json', config)
        write_json(root / 'provenance.json', dict(provenance(config), torch=torch.__version__, numpy=np.__version__,
            opencv=cv2.__version__, device=torch.cuda.get_device_name(), python=platform.python_version(),
            parts_sha256=sha256(config['parts_path']), valid_sha256=sha256(config['valid_path']),
            teacher_cache_sha256=sha256(config['teacher_cache']), source_sha256={p: sha256(p) for p in sources},
            training_folds_sha256=sha256(training / 'folds.json')))
        selected = [dict(rows[i], original_index=i) for i in indices]
        write_json(root / 'samples.json', dict(rows=selected, operators=list(OPERATORS), official_test_used=args.split == 'test'))
        identity_error, cache_error = 0., 0.
        for begin in range(0, len(indices), 32):
            source_ids = indices[begin:begin + 32]
            inputs = []
            for i in source_ids:
                seed = int(hashlib.sha256(f'{rows[i]["sample_id"]}:20261203'.encode()).hexdigest()[:16], 16)
                permutation = np.random.default_rng(seed).permutation(16)
                for operator in OPERATORS:
                    for region in range(3):
                        image = parts[i, region]
                        if operator in ('original', 'identity'):
                            changed = image.copy()
                        elif operator == 'tile_rotate':
                            changed = rotate_tiles(image)
                        else:
                            changed = apply_transform(image, operator, permutation)
                        inputs.append(changed)
            arrays = np.stack(inputs)
            extracted = []
            batch_size = config['encoder_batch_size']
            for start in range(0, len(arrays), batch_size):
                batch = arrays[start:start + batch_size]
                count = len(batch)
                if count < batch_size:
                    batch = np.concatenate([batch, np.repeat(batch[:1], batch_size - count, axis=0)])
                extracted.append(teacher.encode(torch.from_numpy(batch).cuda()).mean(1)[:count].cpu())
            block = torch.cat(extracted).reshape(len(source_ids), len(OPERATORS), 3, 384)
            identity_error = max(identity_error, float((block[:, 0] - block[:, 1]).abs().max()))
            cache_error = max(cache_error, float((block[:, 0] - reference[begin:begin + len(source_ids)]).abs().max()))
            if identity_error > config['identity_tolerance'] or cache_error > config['cache_tolerance']:
                raise ValueError(f'Parity failed: identity={identity_error}, cache={cache_error}')
            means[begin:begin + len(source_ids)] = block
            write_json(root / 'status.json', dict(state='running', completed=begin + len(source_ids), total=len(indices),
                identity_max_error=identity_error, reference_cache_max_error=cache_error))
            print(f'{begin + len(source_ids)}/{len(indices)} identity={identity_error:.3g} cache={cache_error:.3g}', flush=True)
        torch.save(dict(means=means, sample_ids=[r['sample_id'] for r in selected], operators=list(OPERATORS)), root / 'appearance-means.pt')
        write_json(root / 'summary.json', dict(n_samples=len(indices), operators=list(OPERATORS),
            identity_max_error=identity_error, reference_cache_max_error=cache_error,
            feature_sha256=sha256(root / 'appearance-means.pt'), encoder_updated=False, training_performed=False,
            official_test_evaluations=int(args.split == 'test'), independent_final_test=False,
            evaluation_split=args.split, physical_component_claim_supported=False))
        write_json(root / 'status.json', dict(state='completed', finished_at=now()))
    except BaseException as error:
        write_json(root / 'status.json', dict(state='failed', finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
