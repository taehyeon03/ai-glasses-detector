"""Replay checkpoints and report paired, product-weighted region comparisons."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from camera_glasses.evaluation.product_disjoint import make_folds, pooled_inputs
from camera_glasses.experiments.records import metrics, sha256, write_json
from camera_glasses.training.input_regions import now
from tools.experiments.validate_run import validate


def product_balanced_accuracy(rows, scores=None):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        value = (row['prediction'] == row['truth']) if scores is None else scores[index]
        grouped[row['truth'], row['product_id']].append(float(value))
    means = {label: [float(np.mean(values)) for (y, _), values in grouped.items() if y == label] for label in (0, 1)}
    if any(not values for values in means.values()):
        raise ValueError('Both classes are required')
    return float(np.mean([np.mean(values) for values in means.values()]))


def paired_contrast(a, b, config):
    keys = ['sample_id', 'seed']
    left = {tuple(r[k] for k in keys): r for r in a}
    right = {tuple(r[k] for k in keys): r for r in b}
    if len(left) != len(a) or set(left) != set(right):
        raise ValueError('Unpaired or duplicate contrast records')
    differences = []
    for key, row in left.items():
        other = right[key]
        if any(row[k] != other[k] for k in ('truth', 'product_id', 'identity_group_id', 'fold')):
            raise ValueError('Contrast identities disagree')
        differences.append(dict(row, difference=float(row['prediction'] == row['truth']) - float(other['prediction'] == other['truth'])))
    products = sorted({r['product_id'] for r in differences})
    seeds = config['seeds']
    matrix = np.zeros((len(products), len(seeds)))
    labels = []
    for i, product in enumerate(products):
        items = [r for r in differences if r['product_id'] == product]
        labels.append(items[0]['truth'])
        for j, seed in enumerate(seeds):
            matrix[i, j] = np.mean([r['difference'] for r in items if r['seed'] == seed])
    labels = np.array(labels)
    rng = np.random.default_rng(config['bootstrap_seed'])
    repeats = config['bootstrap_repeats']
    seed_draws = rng.integers(len(seeds), size=(repeats, len(seeds)))
    draws = np.zeros(repeats)
    for label in (0, 1):
        ids = np.flatnonzero(labels == label)
        product_draws = rng.choice(ids, size=(repeats, len(ids)))
        draws += .5 * matrix[product_draws[:, :, None], seed_draws[:, None, :]].mean((1, 2))
    mean = float(np.mean([matrix[labels == label].mean() for label in (0, 1)]))
    leave_identity = {}
    for identity in sorted({r['identity_group_id'] for r in differences}):
        selected = [r for r in differences if r['identity_group_id'] != identity]
        remaining_products = {r['product_id'] for r in selected}
        leave_identity[identity] = dict(
            difference=product_balanced_accuracy(selected, [r['difference'] for r in selected]),
            n_products=len(remaining_products), missing_products=sorted(set(products) - remaining_products),
            changes_product_support=remaining_products != set(products))
    by_fold = {str(fold): product_balanced_accuracy(
        [r for r in differences if r['fold'] == fold], [r['difference'] for r in differences if r['fold'] == fold])
        for fold in range(config['folds'])}
    by_seed = {str(seed): float(np.mean([matrix[labels == label, j].mean() for label in (0, 1)])) for j, seed in enumerate(seeds)}
    q = .05 / (2 * config['primary_family_size'])
    return dict(mean_difference=mean, conditional_product_interval95=np.quantile(draws, [.025, .975]).tolist(),
        conditional_family_adjusted_interval=np.quantile(draws, [q, 1 - q]).tolist(),
        by_fold=by_fold, by_seed=by_seed, leave_one_identity_out=leave_identity,
        unit='product-weighted balanced accuracy difference, not probability difference',
        n_products=len(products), n_identities=len(leave_identity),
        joint_product_identity_uncertainty_supported=False,
        conditional_interpretation='Product and training-seed resampling conditional on the three observed evaluation identities; not a population-level identity CI')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, output = Path(args.run), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'status.json', dict(state='running', started_at=now()))
    try:
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        if json.loads((root / 'status.json').read_text())['state'] != 'completed':
            raise ValueError('Training has not completed')
        config = json.loads((root / 'config.json').read_text())
        provenance = json.loads((root / 'provenance.json').read_text())
        if sha256(config['metadata_path']) != provenance['metadata_sha256']:
            raise ValueError('Metadata changed')
        if sha256(config['teacher_cache']) != provenance['teacher_cache_sha256']:
            raise ValueError('Feature cache changed')
        original = json.loads(Path(config['metadata_path']).read_text())['rows']
        eligible = [i for i, row in enumerate(original) if row['split'] in ('train', 'validation')]
        rows = [original[i] for i in eligible]
        saved = torch.load(config['teacher_cache'], map_location='cpu', weights_only=True)
        features = pooled_inputs(saved['tokens'][eligible]); del saved
        labels = torch.tensor([r['label'] for r in rows], dtype=torch.long)
        folds = make_folds(rows, np.load(config['valid_path'])[eligible], config)
        if folds != json.loads((root / 'folds.json').read_text())['folds']:
            raise ValueError('Splits do not reproduce')
        grouped, checks, errors = defaultdict(list), [], []
        for fold in folds:
            for seed in config['seeds']:
                for policy in config['policies']:
                    run = root / f'fold-{fold["fold"]}-{policy}-s{seed}'
                    checks.append(validate(run))
                    checkpoint = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=True)
                    model = torch.nn.Linear(384, 2); model.load_state_dict(checkpoint['model'])
                    conditions = [(policy, policy, 'development_holdout-predictions.jsonl')]
                    if policy == 'all':
                        conditions += [('omit_right', 'left_center', 'ablation-left_center.jsonl'),
                                       ('omit_center', 'left_right', 'ablation-left_right.jsonl'),
                                       ('omit_left', 'center_right', 'ablation-center_right.jsonl')]
                    ids = torch.tensor(fold['indices']['development_holdout'], dtype=torch.long)
                    for condition, input_policy, filename in conditions:
                        predictions = [json.loads(line) for line in (run / filename).read_text().splitlines()]
                        if [r['sample_id'] for r in predictions] != [rows[i]['sample_id'] for i in ids]:
                            raise ValueError('Replay rows changed')
                        logits = model(features[input_policy][ids])
                        probabilities = logits.softmax(1)[:, 1]
                        error = float((probabilities - torch.tensor([r['camera_probability'] for r in predictions])).abs().max())
                        if error > 1e-6 or not torch.equal(probabilities >= .5, torch.tensor([r['prediction'] for r in predictions], dtype=torch.bool)):
                            raise ValueError('Checkpoint predictions do not reproduce')
                        replay_metrics = metrics(labels[ids].tolist(), (probabilities >= .5).long().tolist(), F.cross_entropy(logits, labels[ids]).item())
                        expected_metrics = json.loads((run / 'summary.json').read_text())
                        expected_metrics = expected_metrics['final']['development_holdout'] if condition == policy else expected_metrics['ablations'][input_policy]
                        if replay_metrics != expected_metrics:
                            raise ValueError('Checkpoint metrics do not reproduce')
                        errors.append(error)
                        grouped[condition].extend(dict(r, fold=fold['fold'], seed=seed) for r in predictions)
        for condition, values in grouped.items():
            for seed in config['seeds']:
                ids = [r['sample_id'] for r in values if r['seed'] == seed]
                expected = {rows[i]['sample_id'] for f in folds for i in f['indices']['development_holdout']}
                if len(ids) != len(expected) or set(ids) != expected:
                    raise ValueError('OOF predictions missing or repeated')
        performance = {}
        for condition, values in grouped.items():
            by_seed = []
            for seed in config['seeds']:
                selected = [r for r in values if r['seed'] == seed]
                loss = float(np.mean([-np.log(max(r['camera_probability'] if r['truth'] else 1 - r['camera_probability'], 1e-12)) for r in selected]))
                by_seed.append(dict(seed=seed, product_balanced_accuracy=product_balanced_accuracy(selected),
                    **metrics([r['truth'] for r in selected], [r['prediction'] for r in selected], loss)))
            names = ('product_balanced_accuracy', 'accuracy', 'macro_f1', 'camera_recall', 'false_positive_rate')
            performance[condition] = dict(by_seed=by_seed, mean={k: float(np.mean([r[k] for r in by_seed])) for k in names})
        contrasts = {}
        for a, b in itertools.combinations(('left', 'center', 'right'), 2):
            contrasts[f'single_{a}-minus-{b}'] = paired_contrast(grouped[a], grouped[b], config)
            contrasts[f'omission_{a}-minus-{b}'] = paired_contrast(grouped['omit_' + b], grouped['omit_' + a], config)
        comparison = dict(method='product_disjoint_regions', performance=performance, primary_contrasts=contrasts,
            source_run=str(root), official_test_evaluations=0, independent_final_test=False,
            physical_component_claim_supported=False, universal_region_claim_supported=False,
            joint_product_identity_uncertainty_supported=False,
            selection='No policies, thresholds or checkpoints selected from the outer results',
            max_replay_probability_error=max(errors), checkpoints_replayed=len(checks),
            n_outer_images=len(next(iter(grouped.values()))) // len(config['seeds']),
            n_outer_products=len({r['product_id'] for r in next(iter(grouped.values()))}),
            proof_status='insufficient for a universal physical component claim', jetson_validation='pending')
        write_json(output / 'comparison.json', comparison)
        write_json(output / 'run-checks.json', dict(checks=checks))
        write_json(output / 'status.json', dict(state='completed', finished_at=now()))
        print(json.dumps(dict(performance={k: v['mean'] for k, v in performance.items()},
            contrasts={k: dict(mean=v['mean_difference'], conditional_ci=v['conditional_family_adjusted_interval'], by_fold=v['by_fold']) for k, v in contrasts.items()},
            checkpoints_replayed=len(checks), max_replay_probability_error=max(errors)), indent=2))
    except BaseException as error:
        write_json(output / 'status.json', dict(state='failed', finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
