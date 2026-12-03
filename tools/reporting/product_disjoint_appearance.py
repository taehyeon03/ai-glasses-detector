"""Evaluate held-out-product probes under predeclared appearance changes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from camera_glasses.evaluation.product_disjoint import POLICIES
from camera_glasses.experiments.records import append_jsonl, metrics, sha256, write_json
from camera_glasses.training.input_regions import now
from tools.reporting.product_disjoint_regions import paired_contrast, product_balanced_accuracy


def binary_auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError('AUC requires both classes')
    return float(((positive[:, None] > negative[None, :]) + .5 * (positive[:, None] == negative[None, :])).mean())


def summarize_condition(rows, seeds):
    result = []
    for seed in seeds:
        selected = [r for r in rows if r['seed'] == seed]
        actual, pred = [r['truth'] for r in selected], [r['prediction'] for r in selected]
        probabilities = [r['camera_probability'] for r in selected]
        loss = float(np.mean([-np.log(max(p if y else 1 - p, 1e-12)) for y, p in zip(actual, probabilities)]))
        products = defaultdict(list)
        for row in selected:
            products[row['truth'], row['product_id']].append(row['camera_probability'])
        product_scores = [(key[0], np.mean(values)) for key, values in products.items()]
        fold_auc = {str(fold): binary_auc([r['truth'] for r in selected if r['fold'] == fold],
            [r['camera_probability'] for r in selected if r['fold'] == fold]) for fold in sorted({r['fold'] for r in selected})}
        result.append(dict(seed=seed, **metrics(actual, pred, loss),
            product_balanced_accuracy=product_balanced_accuracy(selected), frame_auc=binary_auc(actual, probabilities),
            product_mean_score_auc=binary_auc([y for y, _ in product_scores], [p for _, p in product_scores]), by_fold_auc=fold_auc))
    fields = ('product_balanced_accuracy', 'accuracy', 'macro_f1', 'camera_recall', 'false_positive_rate', 'frame_auc', 'product_mean_score_auc')
    return dict(by_seed=result, mean={field: float(np.mean([row[field] for row in result])) for field in fields})


def paired_auc_contrast(a, b, config):
    products = sorted({r['product_id'] for r in a})
    seeds = config['seeds']
    expected = {(r['sample_id'], r['seed']) for r in a}
    if expected != {(r['sample_id'], r['seed']) for r in b}:
        raise ValueError('Unpaired AUC comparison')
    matrices = []
    labels = np.array([next(r['truth'] for r in a if r['product_id'] == p) for p in products])
    for records in (a, b):
        grouped = defaultdict(list)
        for row in records:
            grouped[row['product_id'], row['seed']].append(row['camera_probability'])
        matrices.append(np.array([[np.mean(grouped[p, seed]) for seed in seeds] for p in products]))
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    rng = np.random.default_rng(config['bootstrap_seed'])
    n = config['bootstrap_repeats']
    pos_draw = rng.choice(positive, size=(n, len(positive)))
    neg_draw = rng.choice(negative, size=(n, len(negative)))
    seed_draw = rng.integers(len(seeds), size=(n, len(seeds)))
    draws = np.zeros(n)
    for j in range(len(seeds)):
        for sign, matrix in zip((1, -1), matrices):
            pos = matrix[pos_draw, seed_draw[:, j, None]]
            neg = matrix[neg_draw, seed_draw[:, j, None]]
            draws += sign * ((pos[:, :, None] > neg[:, None, :]) + .5 * (pos[:, :, None] == neg[:, None, :])).mean((1, 2)) / len(seeds)
    by_seed = {str(seed): binary_auc(labels, matrices[0][:, j]) - binary_auc(labels, matrices[1][:, j]) for j, seed in enumerate(seeds)}
    by_fold = {}
    for fold in range(config['folds']):
        matched = {r['product_id'] for r in a if r['fold'] == fold}
        mask = np.array([p in matched for p in products])
        by_fold[str(fold)] = float(np.mean([binary_auc(labels[mask], matrices[0][mask, j]) - binary_auc(labels[mask], matrices[1][mask, j]) for j in range(len(seeds))]))
    q = .05 / (2 * config['primary_family_size'])
    return dict(mean_difference=float(np.mean(list(by_seed.values()))),
        conditional_product_interval95=np.quantile(draws, [.025, .975]).tolist(),
        conditional_family_adjusted_interval=np.quantile(draws, [q, 1-q]).tolist(),
        by_seed=by_seed, by_fold=by_fold, n_products=len(products),
        unit='AUC difference of product-mean scores, averaged over training seeds',
        joint_product_identity_uncertainty_supported=False)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, output = Path(args.features), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'status.json', dict(state='running', started_at=now()))
    try:
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        if json.loads((source / 'status.json').read_text())['state'] != 'completed':
            raise ValueError('Feature extraction not complete')
        config = json.loads((source / 'config.json').read_text())
        config['primary_family_size'] = max(12, config['primary_family_size'])
        summary = json.loads((source / 'summary.json').read_text())
        if summary['feature_sha256'] != sha256(source / 'appearance-means.pt'):
            raise ValueError('Features changed')
        training = Path(config['training_run'])
        folds = json.loads((training / 'folds.json').read_text())
        selected = json.loads((source / 'samples.json').read_text())['rows']
        saved = torch.load(source / 'appearance-means.pt', map_location='cpu', weights_only=True)
        operators = saved['operators']; means = saved['means']
        if saved['sample_ids'] != [r['sample_id'] for r in selected] or operators != config['operators']:
            raise ValueError('Feature sample identity changed')
        lookup = {row['sample_id']: i for i, row in enumerate(selected)}
        groups = defaultdict(list)
        checkpoint_hashes = {}
        with (output / 'predictions.jsonl').open('x') as stream:
            for fold in folds['folds']:
                if config.get('evaluation_split', 'validation') == 'test':
                    sids = [r['sample_id'] for r in selected if r['product_id'] in fold['outer_products']]
                else:
                    sids = [folds['eligible_sample_ids'][i] for i in fold['indices']['development_holdout']]
                ids = torch.tensor([lookup[sid] for sid in sids], dtype=torch.long)
                for seed in config['seeds']:
                    for policy in config['policies']:
                        run = training / f'fold-{fold["fold"]}-{policy}-s{seed}'
                        checkpoint_hashes[run.name] = sha256(run / 'checkpoint.pt')
                        if checkpoint_hashes[run.name] != json.loads((run / 'summary.json').read_text())['checkpoint_sha256']:
                            raise ValueError('Checkpoint changed')
                        state = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=True)
                        network = torch.nn.Linear(384, 2); network.load_state_dict(state['model'])
                        for oi, operator in enumerate(operators):
                            inputs = F.normalize(means[ids, oi][:, list(POLICIES[policy])].mean(1), dim=1)
                            logits = network(inputs); probs = logits.softmax(1)[:, 1]
                            for local, index in enumerate(ids.tolist()):
                                original = selected[index]
                                if original['split'] != config.get('evaluation_split', 'validation'):
                                    raise ValueError('Non-development sample in new assay')
                                row = {key: original[key] for key in ('sample_id', 'product_id', 'identity_group_id', 'image_sha256')}
                                row.update(truth=original['label'], fold=fold['fold'], seed=seed, policy=policy,
                                    operator=operator, prediction=int(probs[local] >= .5), camera_probability=float(probs[local]))
                                groups[policy, operator].append(row); stream.write(json.dumps(row) + '\n')
                        stream.flush()
        expected = {(r['sample_id'], seed) for r in selected for seed in config['seeds']}
        for values in groups.values():
            if len(values) != len(expected) or {(r['sample_id'], r['seed']) for r in values} != expected:
                raise ValueError('Incomplete conditions or repeated samples')
        for policy in config['policies']:
            original = {(r['sample_id'], r['seed']): r for r in groups[policy, 'original']}
            for row in groups[policy, 'identity']:
                prior = original[row['sample_id'], row['seed']]
                if row['prediction'] != prior['prediction'] or abs(row['camera_probability'] - prior['camera_probability']) > 1e-6:
                    raise ValueError('Identity intervention changed classification')
        performance = {f'{p}/{o}': summarize_condition(values, config['seeds']) for (p, o), values in groups.items()}
        contrasts = {f'original-minus-{operator}': paired_contrast(groups['all', 'original'], groups['all', operator], config)
                     for operator in operators if operator not in ('original', 'identity')}
        contrasts['tile_rotate-minus-block_shuffle'] = paired_contrast(groups['all', 'tile_rotate'], groups['all', 'block_shuffle'], config)
        auc_contrasts = {f'original-minus-{operator}': paired_auc_contrast(groups['all', 'original'], groups['all', operator], config)
                         for operator in operators if operator not in ('original', 'identity')}
        auc_contrasts['tile_rotate-minus-block_shuffle'] = paired_auc_contrast(groups['all', 'tile_rotate'], groups['all', 'block_shuffle'], config)
        comparison = dict(method='product_disjoint_appearance', performance=performance, primary_contrasts=contrasts,
            primary_auc_contrasts=auc_contrasts,
            multiplicity_family_size=config['primary_family_size'],
            primary_policy='all', feature_summary=summary, n_images=len(selected), checkpoints=len(checkpoint_hashes),
            predictions_sha256=sha256(output / 'predictions.jsonl'), checkpoint_sha256=checkpoint_hashes,
            official_test_evaluations=int(config.get('evaluation_split') == 'test'), evaluation_split=config.get('evaluation_split', 'validation'),
            independent_final_test=False, training_performed=False,
            physical_component_claim_supported=False, universal_feature_claim_supported=False,
            interpretation='Effects on fixed product-held-out classifiers; conditional on synthetic development data and three evaluation identities; interventions also induce distribution shift')
        write_json(output / 'comparison.json', comparison)
        write_json(output / 'status.json', dict(state='completed', finished_at=now()))
        print(json.dumps(dict(primary_performance={key: value['mean'] for key, value in performance.items() if key.startswith('all/')},
            contrasts={key: dict(mean=value['mean_difference'], conditional_ci=value['conditional_family_adjusted_interval'], by_fold=value['by_fold']) for key, value in contrasts.items()},
            auc_contrasts={key: dict(mean=value['mean_difference'], conditional_ci=value['conditional_family_adjusted_interval']) for key, value in auc_contrasts.items()}), indent=2))
    except BaseException as error:
        write_json(output / 'status.json', dict(state='failed', finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
