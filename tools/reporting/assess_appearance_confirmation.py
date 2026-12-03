"""Check the frozen confirmation criteria without choosing a new model."""
import argparse
import json
from pathlib import Path

from camera_glasses.experiments.records import sha256, write_json


def criterion(estimate, sign=1):
    mean = sign * estimate['mean_difference']
    interval = estimate['conditional_family_adjusted_interval']
    if sign == -1:
        interval = [-interval[1], -interval[0]]
    positive_folds = sum(sign * value > 0 for value in estimate['by_fold'].values())
    positive_seeds = sum(sign * value > 0 for value in estimate['by_seed'].values())
    checks = dict(effect_at_least_3pp=mean >= .03, conditional_adjusted_lower_positive=interval[0] > 0,
                  at_least_four_positive_folds=positive_folds >= 4, at_least_two_positive_seeds=positive_seeds >= 2)
    return dict(mean=mean, interval=interval, positive_folds=positive_folds, positive_seeds=positive_seeds,
                checks=checks, passed=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic', required=True)
    parser.add_argument('--real', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    synthetic = json.loads(Path(args.synthetic).read_text())
    real = json.loads(Path(args.real).read_text())
    if synthetic['evaluation_split'] != 'test':
        raise ValueError('Expected the locked confirmation split')
    effects = synthetic['primary_contrasts']
    criteria = dict(rotation_vs_original=criterion(effects['original-minus-tile_rotate']),
                    rotation_more_harmful_than_block_shuffle=criterion(effects['tile_rotate-minus-block_shuffle'], -1))
    auc = synthetic['primary_auc_contrasts']['original-minus-tile_rotate']
    real_means = {key: value['mean'] for key, value in real['results'].items()}
    output = dict(synthetic_ba_criteria=criteria,
        synthetic_product_auc_decrease=auc,
        product_auc_decrease_established=auc['conditional_family_adjusted_interval'][0] > 0,
        real_observations=real_means,
        real_models_same_as_product_disjoint_probes=False,
        real_independent_test=False,
        physical_aperture_identity_confirmed=False,
        proof_clear=False, commit_authorized_by_proof_gate=False,
        interpretation='The fixed-threshold effect reproduces, but the stronger relative-feature and discrimination claims are not established. Keep records uncommitted; no new threshold or transformation selection from the confirmation split.',
        synthetic_comparison_sha256=sha256(args.synthetic), real_comparison_sha256=sha256(args.real))
    write_json(args.output, output)
    print(json.dumps(dict(criteria=criteria, product_auc_decrease_established=output['product_auc_decrease_established'], proof_clear=False), indent=2))


if __name__ == '__main__':
    main()
