"""Fit region probes without sharing products or people across partitions."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from camera_glasses.evaluation.product_disjoint import make_folds, pooled_inputs, POLICIES
from camera_glasses.experiments.records import append_jsonl, metrics, provenance, sha256, write_json
from camera_glasses.training.input_regions import now


@torch.no_grad()
def evaluate(network, features, labels, ids):
    logits = network(features[ids])
    probs = logits.softmax(1)[:, 1]
    predictions = (probs >= .5).long()
    result = metrics(labels[ids].tolist(), predictions.tolist(), F.cross_entropy(logits, labels[ids]).item())
    return result, probs.tolist(), predictions.tolist()


def record_predictions(run, filename, rows, ids, probabilities, predictions):
    for index, probability, prediction in zip(ids.tolist(), probabilities, predictions, strict=True):
        row = rows[index]
        append_jsonl(run / filename, dict(sample_id=row['sample_id'], product_id=row['product_id'],
            identity_group_id=row['identity_group_id'], regeneration_family_id=row['regeneration_family_id'],
            portrait_reference_sha256=row['portrait_reference_sha256'], image_sha256=row['image_sha256'],
            original_split=row['split'], truth=row['label'], prediction=prediction, camera_probability=probability))


def train_one(config, fold, policy, seed, features, labels, rows, root, shared):
    run = root / f'fold-{fold["fold"]}-{policy}-s{seed}'
    run.mkdir(exist_ok=False)
    settings = dict(config, fold=fold['fold'], policy=policy, seed=seed)
    write_json(run / 'status.json', dict(state='running', started_at=now()))
    try:
        torch.manual_seed(seed)
        network = torch.nn.Linear(384, 2)
        optimizer = torch.optim.AdamW(network.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['epochs'])
        splits = {name: torch.tensor(ids, dtype=torch.long) for name, ids in fold['indices'].items()}
        write_json(run / 'provenance.json', dict(provenance(settings), **shared, device='cpu', torch=torch.__version__,
            numpy=np.__version__, outer_role='development holdout from original validation; never official test'))
        write_json(run / 'data-audit.json', fold)
        write_json(run / 'model.json', dict(architecture='normalized-frozen-region-mean-linear',
            trainable_parameters=770, selected_regions=list(POLICIES[policy]), encoder_updated=False))
        best, state, best_epoch, step = None, None, None, 0
        x = features[policy]
        for epoch in range(1, config['epochs'] + 1):
            network.train()
            train_ids = splits['train']
            for ids in train_ids[torch.randperm(len(train_ids))].split(config['batch_size']):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(network(x[ids]), labels[ids])
                loss.backward(); optimizer.step(); step += 1
                append_jsonl(run / 'steps.jsonl', dict(epoch=epoch, step=step, split='train', loss=loss.item()))
            scheduler.step()
            for split in ('train', 'validation'):
                result, _, _ = evaluate(network, x, labels, splits[split])
                append_jsonl(run / 'metrics.jsonl', dict(epoch=epoch, step=step, split=split, **result))
                if split == 'validation':
                    key = (result['macro_f1'], -result['false_positive_rate'], -result['loss'])
                    if best is None or key > best:
                        best, best_epoch = key, epoch
                        state = {k: v.detach().clone() for k, v in network.state_dict().items()}
            for name, parameter in network.named_parameters():
                append_jsonl(run / 'weight_norms.jsonl', dict(epoch=epoch, step=step, layer=name,
                    l2=parameter.detach().norm().item(), rms=parameter.detach().square().mean().sqrt().item()))
        network.load_state_dict(state)
        torch.save(dict(model=state, config=settings, best_epoch=best_epoch), run / 'checkpoint.pt')
        final = {}
        for split, ids in splits.items():
            result, probabilities, predictions = evaluate(network, x, labels, ids)
            final[split] = result
            record_predictions(run, f'{split}-predictions.jsonl', rows, ids, probabilities, predictions)
            if split == 'development_holdout':
                append_jsonl(run / 'metrics.jsonl', dict(epoch=best_epoch, step=step, split=split, **result))
        ablations = {}
        if policy == 'all':
            for ablation in ('left_center', 'left_right', 'center_right'):
                result, probabilities, predictions = evaluate(network, features[ablation], labels, splits['development_holdout'])
                ablations[ablation] = result
                record_predictions(run, f'ablation-{ablation}.jsonl', rows, splits['development_holdout'], probabilities, predictions)
        summary = dict(method='product_disjoint_regions', best_epoch=best_epoch, threshold=.5, final=final,
            ablations=ablations, checkpoint_sha256=sha256(run / 'checkpoint.pt'), official_test_evaluations=0,
            independent_final_test=False, encoder_updated=False, physical_component_claim_supported=False,
            selection='internal validation macro-F1, lower FPR, lower loss; outer holdout never used',
            jetson_validation='pending')
        write_json(run / 'summary.json', summary)
        write_json(run / 'status.json', dict(state='completed', finished_at=now()))
        return dict(name=run.name, fold=fold['fold'], policy=policy, seed=seed, final=final,
                    ablations=ablations, best_epoch=best_epoch)
    except BaseException as error:
        write_json(run / 'status.json', dict(state='failed', finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'status.json', dict(state='running', started_at=now()))
    try:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        config = json.loads(Path(args.config).read_text())
        metadata = json.loads(Path(config['metadata_path']).read_text())
        if metadata['source_manifest_sha256'] != config['dataset_manifest_sha256']:
            raise ValueError('Dataset changed')
        saved = torch.load(config['teacher_cache'], map_location='cpu', weights_only=True)
        for key, digest in [('metadata_sha256', sha256(config['metadata_path'])),
                            ('parts_metadata_sha256', sha256(config['part_metadata_path'])),
                            ('weights_sha256', config['encoder_sha256'])]:
            if saved['identity'][key] != digest:
                raise ValueError('Feature identity mismatch: ' + key)
        original_rows = metadata['rows']
        if saved['tokens'].shape != (len(original_rows), 4, 16, 384) or len({r['sample_id'] for r in original_rows}) != len(original_rows):
            raise ValueError('Feature row count/order contract changed')
        eligible = [i for i, row in enumerate(original_rows) if row['split'] in ('train', 'validation')]
        rows = [original_rows[i] for i in eligible]
        valid = np.load(config['valid_path'])[eligible]
        folds = make_folds(rows, valid, config)
        features = pooled_inputs(saved['tokens'][eligible])
        del saved
        if any(not torch.isfinite(value).all() for value in features.values()):
            raise ValueError('Nonfinite feature values')
        labels = torch.tensor([r['label'] for r in rows], dtype=torch.long)
        source_paths = ['tools/training/product_disjoint_regions.py', 'camera_glasses/evaluation/product_disjoint.py',
                        'camera_glasses/experiments/records.py']
        source_hashes = {p: sha256(p) for p in source_paths}
        for path in source_paths:
            target = root / 'source-snapshot' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        (root / 'source-diff.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD']))
        (root / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
        shared = dict(source_sha256=source_hashes, teacher_cache_sha256=sha256(config['teacher_cache']),
            metadata_sha256=sha256(config['metadata_path']), encoder_sha256=config['encoder_sha256'],
            valid_sha256=sha256(config['valid_path']), feature_dtype='float32', source_files_snapshotted=True,
            original_test_feature_rows_excluded_from_pooling=1500, python=platform.python_version())
        write_json(root / 'config.json', config)
        write_json(root / 'folds.json', dict(folds=folds, eligible_sample_ids=[r['sample_id'] for r in rows],
            original_counts={split: sum(r['split'] == split for r in original_rows) for split in ('train', 'validation', 'test')},
            official_test_used=False))
        write_json(root / 'provenance.json', dict(provenance(config), **shared))
        completed = []
        for fold in folds:
            for seed in config['seeds']:
                for policy in config['policies']:
                    result = train_one(config, fold, policy, seed, features, labels, rows, root, shared)
                    completed.append(result)
                    write_json(root / 'status.json', dict(state='running', stage=result['name'], completed=len(completed),
                        expected=len(folds) * len(config['seeds']) * len(config['policies'])))
                    print(f'{len(completed)}: {result["name"]} outer_f1={result["final"]["development_holdout"]["macro_f1"]:.4f}', flush=True)
        write_json(root / 'summary.json', dict(runs=completed, completed=len(completed), method=config['method'],
            official_test_evaluations=0, independent_final_test=False, physical_component_claim_supported=False,
            folds_sha256=sha256(root / 'folds.json'), config_sha256=sha256(root / 'config.json'), jetson_validation='pending'))
        write_json(root / 'status.json', dict(state='completed', finished_at=now(), completed=len(completed)))
    except BaseException as error:
        write_json(root / 'status.json', dict(state='failed', finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
