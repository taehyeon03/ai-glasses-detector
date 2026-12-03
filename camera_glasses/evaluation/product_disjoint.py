"""Product/identity-disjoint folds and fixed region representations."""
import hashlib
import math

import torch
import torch.nn.functional as F

from camera_glasses.experiments.records import audit_splits

POLICIES = {
    'all': (0, 1, 2), 'left': (0,), 'center': (1,), 'right': (2,),
    'left_center': (0, 1), 'left_right': (0, 2), 'center_right': (1, 2),
}


def rank(value, salt):
    return hashlib.sha256(f'{salt}:{value}'.encode()).hexdigest()


def make_folds(rows, valid, config):
    products = {}
    for row in rows:
        if row['split'] not in ('train', 'validation'):
            continue
        product, label = row['product_id'], row['label']
        if product in products and products[product] != label:
            raise ValueError('A product has inconsistent class labels')
        products[product] = label
    by_class = {label: sorted([p for p, y in products.items() if y == label],
        key=lambda p: rank(p, config['split_seed'])) for label in (0, 1)}
    if any(len(p) < config['folds'] + 2 for p in by_class.values()):
        raise ValueError('Not enough products for outer and inner partitions')
    assignment = {p: i % config['folds'] for values in by_class.values() for i, p in enumerate(values)}
    identities = sorted({r['identity_group_id'] for r in rows if r['split'] == 'train'},
                        key=lambda p: rank(p, config['split_seed']))
    inner_identities = set(identities[:config['inner_identity_count']])
    if not inner_identities or len(inner_identities) == len(identities):
        raise ValueError('Both training and internal validation identities are required')
    output = []
    for fold in range(config['folds']):
        outer = {p for p, k in assignment.items() if k == fold}
        inner = set()
        for label in (0, 1):
            remaining = sorted([p for p in by_class[label] if p not in outer],
                               key=lambda p: rank(p, f'{config["split_seed"]}:{fold}:inner'))
            count = max(1, math.ceil(len(remaining) * config['inner_product_fraction']))
            inner.update(remaining[:count])
        split_ids = dict(train=[], validation=[], development_holdout=[])
        excluded = dict(geometry_missing=[], unused_cross_combination=[], unrelated_validation=[], official_test=[])
        for i, row in enumerate(rows):
            if row['split'] == 'test':
                excluded['official_test'].append(i)
            elif not bool(valid[i].all()):
                excluded['geometry_missing'].append(i)
            elif row['split'] == 'validation':
                if row['product_id'] in outer:
                    split_ids['development_holdout'].append(i)
                else:
                    excluded['unrelated_validation'].append(i)
            elif row['split'] == 'train':
                p, identity = row['product_id'], row['identity_group_id']
                if p not in outer | inner and identity not in inner_identities:
                    split_ids['train'].append(i)
                elif p in inner and identity in inner_identities:
                    split_ids['validation'].append(i)
                else:
                    excluded['unused_cross_combination'].append(i)
            else:
                raise ValueError('Unknown original split')
        selected = {name: [rows[i] for i in ids] for name, ids in split_ids.items()}
        audit = audit_splits(selected)
        product_sets = {name: {r['product_id'] for r in values} for name, values in selected.items()}
        for a, b in [('train', 'validation'), ('train', 'development_holdout'), ('validation', 'development_holdout')]:
            if product_sets[a] & product_sets[b]:
                raise ValueError('Cross-partition product leakage')
        if any({r['label'] for r in values} != {0, 1} for values in selected.values()):
            raise ValueError('A partition does not contain both classes')
        output.append(dict(fold=fold, indices=split_ids, excluded=excluded,
            outer_products=sorted(outer), inner_products=sorted(inner), inner_identities=sorted(inner_identities),
            audit=audit, product_overlap=0, partition_counts={name: {
                'n': len(values), 'classes': {str(y): sum(r['label'] == y for r in values) for y in (0, 1)},
                'products': len(product_sets[name]), 'identities': len({r['identity_group_id'] for r in values})}
                for name, values in selected.items()}))
    heldout = [i for item in output for i in item['indices']['development_holdout']]
    expected = {i for i, r in enumerate(rows) if r['split'] == 'validation' and bool(valid[i].all())}
    if len(heldout) != len(set(heldout)) or set(heldout) != expected:
        raise ValueError('Outer folds do not cover each eligible validation sample once')
    return output


def pooled_inputs(tokens):
    local_means = tokens[:, 1:].mean(2)
    return {name: F.normalize(local_means[:, list(indices)].mean(1), dim=1)
            for name, indices in POLICIES.items()}


def validate_probe_collection(root, summary, provenance):
    import json
    from camera_glasses.experiments.records import sha256
    from tools.experiments.validate_run import validate

    config = provenance['config']
    if json.loads((root / 'config.json').read_text()) != config or sha256(root / 'config.json') != summary['config_sha256']:
        raise ValueError('Collection config changed')
    if sha256(root / 'folds.json') != summary['folds_sha256']:
        raise ValueError('Collection folds changed')
    folds = json.loads((root / 'folds.json').read_text())
    if folds['official_test_used'] or {f['fold'] for f in folds['folds']} != set(range(config['folds'])) or len(folds['folds']) != config['folds']:
        raise ValueError('Invalid collection folds')
    if any(summary[key] != expected for key, expected in (
        ('official_test_evaluations', 0), ('independent_final_test', False), ('physical_component_claim_supported', False))):
        raise ValueError('Unsupported collection claim')
    for name, digest in provenance['source_sha256'].items():
        if sha256(root / 'source-snapshot' / name) != digest:
            raise ValueError('Collection source snapshot changed')
    if len(set(config['seeds'])) != len(config['seeds']) or len(set(config['policies'])) != len(config['policies']):
        raise ValueError('Repeated collection condition')
    expected = {f'fold-{fold}-{policy}-s{seed}': (fold, policy, seed)
                for fold in range(config['folds']) for policy in config['policies'] for seed in config['seeds']}
    runs = summary['runs']
    if not expected or len(runs) != len(expected) or {r['name'] for r in runs} != set(expected):
        raise ValueError('Incomplete or repeated collection runs')
    if summary['completed'] != len(expected) or json.loads((root / 'status.json').read_text())['completed'] != len(expected):
        raise ValueError('Collection completion count changed')
    if {p.name for p in root.glob('fold-*') if p.is_dir()} != set(expected):
        raise ValueError('Missing or unexpected collection child')
    for record in runs:
        name = record['name']
        fold, policy, seed = expected[name]
        if (record['fold'], record['policy'], record['seed']) != (fold, policy, seed):
            raise ValueError('Collection condition identity changed')
        child = root / name
        child_provenance = json.loads((child / 'provenance.json').read_text())
        if child_provenance['config'] != dict(config, fold=fold, policy=policy, seed=seed):
            raise ValueError('Child config disagrees with collection')
        if child_provenance['source_sha256'] != provenance['source_sha256']:
            raise ValueError('Child source identity disagrees with collection')
        validate(child)
        child_summary = json.loads((child / 'summary.json').read_text())
        if any(record[key] != child_summary[key] for key in ('final', 'ablations', 'best_epoch')):
            raise ValueError('Child summary disagrees with collection')
    return dict(valid=True, method='product_disjoint_regions', aggregate=True, completed_runs=len(expected),
                official_test_evaluations=0, independent_final_test=False, jetson_validation='pending')


def validate_probe_run(root, summary, provenance):
    import json
    from pathlib import Path
    from camera_glasses.experiments.records import sha256, metrics
    root = Path(root)
    config = provenance['config']
    if summary['checkpoint_sha256'] != sha256(root / 'checkpoint.pt'):
        raise ValueError('Checkpoint changed')
    for name, digest in provenance['source_sha256'].items():
        if sha256(root.parent / 'source-snapshot' / name) != digest:
            raise ValueError('Source snapshot changed')
    fold = json.loads((root / 'data-audit.json').read_text())
    all_folds = json.loads((root.parent / 'folds.json').read_text())
    if fold != all_folds['folds'][config['fold']]:
        raise ValueError('Fold changed')
    if fold['product_overlap'] != 0 or all_folds['official_test_used']:
        raise ValueError('Product leakage or official test use')
    logs = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
    epochs = set(range(1, config['epochs'] + 1))
    for split in ('train', 'validation'):
        values = [r for r in logs if r['split'] == split]
        if len(values) != len(epochs) or {r['epoch'] for r in values} != epochs:
            raise ValueError('Missing epoch metrics')
        for row in values:
            if not math.isfinite(row['loss']) or row['loss'] < 0 or sum(map(sum, row['confusion_matrix'])) != row['n']:
                raise ValueError('Invalid epoch metric')
            if row['class_order'] != ['ordinary_glasses', 'camera_glasses']:
                raise ValueError('Class order changed')
    validation = [r for r in logs if r['split'] == 'validation']
    chosen = max(validation, key=lambda r: (r['macro_f1'], -r['false_positive_rate'], -r['loss']))
    if chosen['epoch'] != summary['best_epoch']:
        raise ValueError('Checkpoint selection does not match internal validation')
    outer = [r for r in logs if r['split'] == 'development_holdout']
    if len(outer) != 1 or any(r['split'] == 'test' for r in logs):
        raise ValueError('Unexpected outer/official test evaluation')
    records = {}
    for split in ('train', 'validation', 'development_holdout'):
        rows = [json.loads(line) for line in (root / f'{split}-predictions.jsonl').read_text().splitlines()]
        if len(rows) != len(fold['indices'][split]) or len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError('Prediction count mismatch')
        expected_ids = {all_folds['eligible_sample_ids'][i] for i in fold['indices'][split]}
        if {r['sample_id'] for r in rows} != expected_ids:
            raise ValueError('Wrong samples in partition')
        for row in rows:
            if row['original_split'] == 'test' or not 0 <= row['camera_probability'] <= 1:
                raise ValueError('Invalid prediction or official test accessed')
            if row['prediction'] != int(row['camera_probability'] >= .5):
                raise ValueError('Threshold changed')
        measured = metrics([r['truth'] for r in rows], [r['prediction'] for r in rows], summary['final'][split]['loss'])
        if measured != summary['final'][split]:
            raise ValueError('Final metrics do not reproduce')
        records[split] = rows
    audit_splits(records)
    for a, b in [('train', 'validation'), ('train', 'development_holdout'), ('validation', 'development_holdout')]:
        if {r['product_id'] for r in records[a]} & {r['product_id'] for r in records[b]}:
            raise ValueError('Product overlap in predictions')
    norm_logs = [json.loads(line) for line in (root / 'weight_norms.jsonl').read_text().splitlines()]
    if len(norm_logs) != 2 * config['epochs']:
        raise ValueError('Missing layer norm records')
    if summary['official_test_evaluations'] != 0 or summary['independent_final_test'] or summary['physical_component_claim_supported']:
        raise ValueError('Unsupported test/component claim')
    return dict(valid=True, method='product_disjoint_regions', epochs=config['epochs'],
        fold=config['fold'], policy=config['policy'], seed=config['seed'],
        n_outer=len(records['development_holdout']), product_overlap=0, official_test_evaluations=0,
        independent_final_test=False, jetson_validation='pending')
