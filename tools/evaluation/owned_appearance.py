"""Measure frozen classifiers' sensitivity to local input appearance."""
import argparse
from collections import defaultdict
import hashlib
import json
import platform
import shutil
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.source_permissions import assert_picture_manifest
from camera_glasses.evaluation.video import git_state
from camera_glasses.experiments.records import sha256, write_json
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.stable_region_heads import create_head
from camera_glasses.training.input_regions import now
from tools.evaluation.lens_evidence import prepare, encode

OPERATORS = ('grayscale', 'blur_sigma1', 'blur_sigma3', 'block_shuffle')


def apply_transform(chw, operator, permutation):
    image = chw.transpose(1, 2, 0)
    if operator == 'grayscale':
        image = np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[:, :, None], 3, 2)
    elif operator.startswith('blur_'):
        kernel, sigma = (5, 1) if operator == 'blur_sigma1' else (15, 3)
        image = cv2.GaussianBlur(image, (kernel, kernel), sigma)
    elif operator == 'block_shuffle':
        tiles = image.reshape(4, 28, 4, 28, 3).transpose(0, 2, 1, 3, 4).reshape(16, 28, 28, 3)
        image = tiles[permutation].reshape(4, 4, 28, 28, 3).transpose(0, 2, 1, 3, 4).reshape(112, 112, 3)
    elif operator == 'tile_rotate':
        tiles = image.reshape(4, 28, 4, 28, 3).transpose(0, 2, 1, 3, 4)
        image = tiles[:, :, ::-1, ::-1, :].transpose(0, 2, 1, 3, 4).reshape(112, 112, 3)
    else:
        raise ValueError(operator)
    return np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        if row['operator'] not in ('original', 'identity'):
            key = (row['label'], row['kind'], row['group'], row['operator'])
            groups[key][row['case_id']][row['seed']].append(row)
    results = []
    for (label, kind, group, operator), videos in groups.items():
        per_video = []
        for case, seeds in videos.items():
            values = {field: float(np.mean([np.mean([r[field] for r in frames]) for frames in seeds.values()]))
                      for field in ('correct_probability_drop', 'correct_margin_drop')}
            per_video.append(dict(case_id=case, **values))
        item = dict(label=label, kind=kind, group=group, operator=operator,
                    n_images=len({r['sample_id'] for seeds in videos.values() for frames in seeds.values() for r in frames}),
                    n_videos=len(videos), per_video=per_video)
        for field in ('correct_probability_drop', 'correct_margin_drop'):
            item['mean_' + field] = float(np.mean([v[field] for v in per_video]))
            item['leave_one_video_out_' + field] = {
                v['case_id']: float(np.mean([other[field] for other in per_video if other['case_id'] != v['case_id']]))
                for v in per_video} if len(per_video) > 1 else {}
        results.append(item)
    baselines = []
    for kind, seed in sorted({(r['kind'], r['seed']) for r in rows}):
        original = [r for r in rows if (r['kind'], r['seed'], r['operator']) == (kind, seed, 'original')]
        actual = [r['label'] for r in original]
        predicted = [int(r['probability'] >= .5) for r in original]
        matrix = np.zeros((2, 2), dtype=int)
        np.add.at(matrix, (actual, predicted), 1)
        cm = matrix.tolist()
        denominators = matrix.sum(0) + matrix.sum(1)
        f1 = np.divide(2 * matrix.diagonal(), denominators, out=np.zeros(2), where=denominators != 0)
        baselines.append(dict(kind=kind, seed=seed, n=len(actual), confusion_matrix=cm,
            class_order=['ordinary_glasses', 'camera_glasses'], accuracy=float(np.mean(np.array(actual) == predicted)),
            macro_f1=float(f1.mean()),
            camera_recall=cm[1][1] / sum(cm[1]) if sum(cm[1]) else None,
            false_positive_rate=cm[0][1] / sum(cm[0]) if sum(cm[0]) else None))
    return dict(effects=results, selected_frame_baselines=baselines)


def check_configuration(root, config, provenance):
    raw_config = root / 'input-config.json' if (root / 'input-config.json').is_file() else root / 'config.json'
    if config != provenance['config'] or sha256(raw_config) != provenance['config_sha256'] or json.loads(raw_config.read_text()) != config:
        raise ValueError('Config changed')


def validate_run(root, summary, provenance):
    root = Path(root)
    config = json.loads((root / 'config.json').read_text())
    check_configuration(root, config, provenance)
    if set(provenance['head_sha256']) != {f'{kind}-s{seed}' for kind in config['models'] for seed in config['seeds']}:
        raise ValueError('Missing classifier identity')
    for digest in list(provenance['head_sha256'].values()) + [provenance['encoder_sha256']]:
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid model hash')
    for key, name in [('predictions', 'predictions.jsonl'), ('source_manifest', 'source-manifest.json'), ('config', 'config.json')]:
        if summary[key + '_sha256'] != sha256(root / name):
            raise ValueError(f'Changed artifact: {name}')
    manifest = json.loads((root / 'source-manifest.json').read_text())
    assert_picture_manifest(manifest)
    if provenance['manifest_sha256'] != sha256(root / 'source-manifest.json'):
        raise ValueError('Manifest changed')
    records = {r['sample_id']: r for r in manifest['records']}
    designs = json.loads((root / 'design.json').read_text())['records']
    skipped = json.loads((root / 'skipped.json').read_text())['records']
    ids = [r['sample_id'] for r in designs] + [r['sample_id'] for r in skipped]
    if len(ids) != len(set(ids)) or set(ids) != set(records):
        raise ValueError('Incomplete sample accounting')
    expected = set()
    for design in designs:
        if sorted(design['permutation']) != list(range(16)):
            raise ValueError('Invalid shuffle permutation')
        specs = [('none', 'original'), ('none', 'identity')]
        groups = [f'region_{i}' for i in np.flatnonzero(np.asarray(design['valid']))] + ['all']
        specs += [(group, operator) for group in groups for operator in config.get('appearance_operators', OPERATORS)]
        for kind in config['models']:
            for seed in config['seeds']:
                expected.update((design['sample_id'], kind, seed, group, operator) for group, operator in specs)
    rows = [json.loads(line) for line in (root / 'predictions.jsonl').read_text().splitlines()]
    found, originals = set(), {}
    for row in rows:
        key = tuple(row[k] for k in ('sample_id', 'kind', 'seed', 'group', 'operator'))
        if key in found:
            raise ValueError('Duplicate prediction')
        found.add(key)
        for field in ('case_id', 'label', 'source_video_sha256', 'rgb_sha256', 'view', 'time'):
            if row[field] != records[row['sample_id']][field]:
                raise ValueError('Prediction source identity changed')
        if not 0 <= row['probability'] <= 1 or not np.isfinite(row['margin']):
            raise ValueError('Invalid prediction')
        model_id = key[:3]
        if row['operator'] == 'original':
            originals[model_id] = row
        if row['operator'] in ('original', 'identity') and row['changed_values'] != 0:
            raise ValueError('No-op changed input')
        base = originals[model_id]
        sign = 1 if row['label'] else -1
        for value, field in [(base['probability'] - row['probability'], 'camera_probability_drop'),
                              (sign * (base['probability'] - row['probability']), 'correct_probability_drop'),
                              (sign * (base['margin'] - row['margin']), 'correct_margin_drop')]:
            if not np.isfinite(row[field]) or abs(value - row[field]) > 1e-6:
                raise ValueError('Incorrect effect')
        if row['changed_values'] == 0 and abs(row['margin'] - base['margin']) > 1e-6:
            raise ValueError('No-op changed output')
    if found != expected or len(rows) != summary['n_predictions']:
        raise ValueError('Missing predictions')
    recomputed = summarize(rows)
    if any(summary[key] != recomputed[key] for key in recomputed):
        raise ValueError('Summary does not reproduce')
    if any(summary[key] is not False for key in ('training_performed', 'independent_final_test', 'physical_component_claim_supported')):
        raise ValueError('Unsupported claim')
    if 'local_means_sha256' in summary:
        if sha256(root / 'local-means.pt') != summary['local_means_sha256']:
            raise ValueError('Local feature export changed')
        for filename, digest in json.loads((root / 'source-hashes.json').read_text()).items():
            if sha256(root / 'source-snapshot' / filename) != digest:
                raise ValueError('Source snapshot changed')
    return dict(valid=True, method='prepared_appearance_analysis', images=len(designs), skipped=len(skipped),
                predictions=len(rows), complete_coverage=True, summary_reproduced=True,
                training_epochs=0, independent_final_tests=0, jetson_validation='pending')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    started = now()
    write_json(root / 'status.json', dict(state='running', started_at=started))
    try:
        config = json.loads(Path(args.config).read_text())
        manifest = json.loads(Path(config['scan_manifest']).read_text())
        assert_picture_manifest(manifest)
        review = Path(config['review_root'])
        if sha256(review / 'metadata.json') != manifest['metadata_sha256']:
            raise ValueError('Metadata changed')
        if sha256(config['view_review']) != manifest['view_review_sha256']:
            raise ValueError('Selection changed')
        metadata = {r['sample_id']: r for r in json.loads((review / 'metadata.json').read_text())['rows']}
        torch.set_num_threads(2); cv2.setNumThreads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        teacher = TeacherForInference(config).cuda().eval().requires_grad_(False)
        heads, hashes = {}, {}
        for kind in config['models']:
            for seed in config['seeds']:
                folder = Path(config['baseline_runs']) / f'anatomical-s{seed}' if kind == 'max_prototype' else Path(config['follow_runs']) / f'anatomical__mean_linear-s{seed}'
                checkpoint = folder / 'checkpoint.pt'
                head = create_head(kind).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
                heads[kind, seed] = head
                hashes[f'{kind}-s{seed}'] = sha256(checkpoint)
        write_json(root / 'config.json', config)
        shutil.copy2(args.config, root / 'input-config.json')
        write_json(root / 'source-manifest.json', manifest)
        write_json(root / 'provenance.json', dict(config=config, config_sha256=sha256(args.config),
            manifest_sha256=sha256(config['scan_manifest']), command=sys.argv, started_at=started,
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
            device=torch.cuda.get_device_name(), head_sha256=hashes,
            encoder_sha256=sha256(Path(config['teacher_dir']) / 'model.safetensors'), **git_state()))
        if config.get('export_local_means'):
            source_files = ['tools/evaluation/owned_appearance.py', 'tools/evaluation/lens_evidence.py',
                            'camera_glasses/models/part_prototypes.py', 'camera_glasses/training/mobilenet.py']
            for filename in source_files:
                target = root / 'source-snapshot' / filename
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(filename, target)
            write_json(root / 'source-hashes.json', {filename: sha256(filename) for filename in source_files})
        rows, designs, skipped, feature_records, feature_means = [], [], [], [], []
        with (root / 'predictions.jsonl').open('x') as stream:
            for record in manifest['records']:
                sid = record['sample_id']; meta = metadata[sid]
                if meta['geometry'] is None:
                    skipped.append(dict(sample_id=sid, reason='geometry_missing'))
                    continue
                rgb = np.asarray(Image.open(meta['path']).convert('RGB'))
                if hashlib.sha256(rgb.tobytes()).hexdigest() != record['rgb_sha256']:
                    raise ValueError('RGB changed')
                _, transform = letterbox(Image.fromarray(rgb), 224)
                baseline, valid = prepare(rgb, meta['geometry'], transform)
                seed = int(hashlib.sha256(f'{sid}:20261203'.encode()).hexdigest()[:16], 16)
                permutation = np.random.default_rng(seed).permutation(16)
                inputs = [baseline, baseline.copy()]
                specs = [('none', 'original'), ('none', 'identity')]
                active = np.flatnonzero(valid).tolist()
                for group, indices in [(f'region_{i}', [i]) for i in active] + [('all', active)]:
                    for operator in config.get('appearance_operators', OPERATORS):
                        changed = baseline.copy()
                        for index in indices:
                            changed[index] = apply_transform(baseline[index], operator, permutation)
                        inputs.append(changed); specs.append((group, operator))
                tokens = encode(teacher, inputs, config['encoder_batch_size'])
                if config.get('export_local_means'):
                    feature_records.extend(dict(record, group=group, operator=operator) for group, operator in specs)
                    feature_means.append(tokens[:, 1:].mean(2).cpu())
                valid_t = torch.from_numpy(valid).cuda().expand(len(inputs), -1)
                for (kind, head_seed), head in heads.items():
                    logits = head(tokens, valid_t)
                    if not torch.isfinite(logits).all() or (logits[0] - logits[1]).abs().max() > 1e-6:
                        raise ValueError('Nonfinite logits or identity disagreement')
                    probabilities = logits.softmax(1)[:, 1].cpu().numpy()
                    margins = (logits[:, 1] - logits[:, 0]).cpu().numpy()
                    sign = 1 if record['label'] else -1
                    for i, (group, operator) in enumerate(specs):
                        row = dict(record, kind=kind, seed=head_seed, group=group, operator=operator,
                            probability=float(probabilities[i]), margin=float(margins[i]),
                            camera_probability_drop=float(probabilities[0] - probabilities[i]),
                            correct_probability_drop=float(sign * (probabilities[0] - probabilities[i])),
                            correct_margin_drop=float(sign * (margins[0] - margins[i])),
                            changed_values=int(np.count_nonzero(inputs[i] != baseline)))
                        rows.append(row); stream.write(json.dumps(row) + '\n')
                stream.flush()
                designs.append(dict(record, valid=valid.tolist(), shape=list(rgb.shape), permutation=permutation.tolist()))
                print(f'Completed {len(designs)}/{len(manifest["records"])}', flush=True)
        write_json(root / 'design.json', dict(records=designs))
        write_json(root / 'skipped.json', dict(records=skipped))
        summary = dict(summarize(rows), exploratory=True, training_performed=False, independent_final_test=False,
            physical_component_claim_supported=False, sample_unit='video; frames and seeds are repeated measurements',
            input_space='prepared local RGB branches, not source-level physical interventions',
            generalization='supplied products and manifest-selected development frames only; pose is not independently verified',
            cross_group_equal_area_comparison=False, nano_validation='pending', n_predictions=len(rows),
            predictions_sha256=sha256(root / 'predictions.jsonl'), config_sha256=sha256(root / 'config.json'),
            source_manifest_sha256=sha256(root / 'source-manifest.json'))
        if config.get('export_local_means'):
            torch.save(dict(records=feature_records, means=torch.cat(feature_means)), root / 'local-means.pt')
            summary['local_means_sha256'] = sha256(root / 'local-means.pt')
        write_json(root / 'summary.json', summary)
        write_json(root / 'status.json', dict(state='completed', started_at=started, finished_at=now(), analyzed=len(designs), skipped=len(skipped)))
    except BaseException as error:
        write_json(root / 'status.json', dict(state='failed', started_at=started, finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
