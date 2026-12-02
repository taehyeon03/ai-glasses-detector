"""Summarize paired interventions with videos, not frames, as clusters."""
import math

import numpy as np


def effect_value(row, name):
    if name == 'joint_drop':
        return row['joint_probability_drop']
    candidates = row['candidates']
    reference = row['reference_camera_index']
    if name.startswith('assignment_'):
        values = [c['texture_excess_probability_drop'] for c in candidates]
        if not values or any(v is None for v in values):
            return None
        return min(values) if name == 'assignment_lower' else max(values)
    if reference is None:
        return None
    if name == 'reference_drop':
        return candidates[reference]['probability_drop']
    if name == 'reference_texture_excess':
        return candidates[reference]['texture_excess_probability_drop']
    if name == 'reference_minus_other' and len(candidates) == 2:
        return candidates[reference]['probability_drop'] - candidates[1 - reference]['probability_drop']
    return None


def cluster_interval(rows, name, config):
    values = [(row, effect_value(row, name)) for row in rows]
    values = [(row, value) for row, value in values if value is not None]
    cases = sorted({row['case_id'] for row, _ in values})
    seeds = config['seeds']
    if not cases:
        return dict(state='no_comparable_data', n_videos=0, n_frames=0)
    matrix = np.empty((len(cases), len(seeds)))
    for i, case in enumerate(cases):
        for j, seed in enumerate(seeds):
            matched = [v for r, v in values if r['case_id'] == case and r['seed'] == seed]
            if not matched:
                raise ValueError('Unbalanced seed support')
            matrix[i, j] = np.mean(matched)
    rng = np.random.default_rng(config['bootstrap_seed'])
    case_draws = rng.integers(0, len(cases), (config['bootstrap_repeats'], len(cases)))
    seed_draws = rng.integers(0, len(seeds), (config['bootstrap_repeats'], len(seeds)))
    draws = matrix[case_draws[:, :, None], seed_draws[:, None, :]].mean((1, 2))
    adjusted = .05 / (2 * config['primary_family_size'])
    signs = matrix.mean(1)
    positive, negative = int((signs > 1e-12).sum()), int((signs < -1e-12).sum())
    n = positive + negative
    tail = sum(math.comb(n, k) for k in range(max(positive, negative), n + 1)) / 2**n if n else 1
    return dict(state='estimated' if len(cases) >= config['minimum_video_clusters'] else 'insufficient_video_clusters',
                mean=float(matrix.mean()), interval95=np.quantile(draws, [.025, .975]).tolist(),
                primary_family_adjusted_interval=np.quantile(draws, [adjusted, 1 - adjusted]).tolist(),
                n_videos=len(cases), n_frames=len({r['sample_id'] for r, _ in values}),
                by_video={case: float(matrix[i].mean()) for i, case in enumerate(cases)},
                by_seed={str(seed): float(matrix[:, j].mean()) for j, seed in enumerate(seeds)},
                descriptive_cluster_sign_test_p=min(1., 2 * tail),
                unit='probability difference; multiply by 100 for percentage points')


def summarize(rows, designs, skipped, config):
    cohorts = {
        'all_visible_candidates': lambda r: True,
        'frontal_candidates': lambda r: r['view'] == 'frontal_or_nearfrontal',
        'frontal_reference_hypothesis': lambda r: r['view'] == 'frontal_or_nearfrontal' and r['reference_camera_index'] is not None,
    }
    output = {}
    names = ['joint_drop', 'reference_drop', 'reference_texture_excess',
             'reference_minus_other', 'assignment_lower', 'assignment_upper']
    for cohort, include in cohorts.items():
        output[cohort] = {}
        for kind in config['models']:
            for head_state in ['trained', 'random_head']:
                for operator in config['operators']:
                    selected = [r for r in rows if include(r) and r['kind'] == kind
                                and r['head_state'] == head_state and r['operator'] == operator]
                    output[cohort][f'{kind}/{head_state}/{operator}'] = {
                        name: cluster_interval(selected, name, config) for name in names}
    gates = {}
    for kind in config['models']:
        checks = []
        for operator in config['primary_operators']:
            estimates = output['frontal_reference_hypothesis'][f'{kind}/trained/{operator}']
            for name in ['reference_texture_excess', 'reference_minus_other']:
                estimate = estimates[name]
                adequate = estimate.get('state') == 'estimated'
                positive = estimate.get('primary_family_adjusted_interval', [-1])[0] > config['minimum_probability_effect']
                consistent = sum(v > config['minimum_probability_effect'] for v in estimate.get('by_seed', {}).values()) >= 4
                checks.append(dict(operator=operator, contrast=name, enough_video_clusters=adequate,
                                   adjusted_lower_exceeds_threshold=positive, at_least_four_seeds=consistent))
        references = [r for r in rows if cohorts['frontal_reference_hypothesis'](r)]
        physical_identity = bool(references) and all(r['physical_identity_confirmed'] for r in references)
        gates[kind] = dict(checks=checks, independent_camera_identity_confirmed=physical_identity,
                           unconditional_lens_claim_supported=physical_identity and all(
                               c['enough_video_clusters'] and c['adjusted_lower_exceeds_threshold'] and c['at_least_four_seeds'] for c in checks))
    outside = [d['sample_id'] for d in designs if all(not any(c['target_profile']) for c in d['controls'])]
    return dict(cohorts=output, claim_gates=gates, n_analyzed_frames=len(designs), n_skipped=len(skipped),
                skipped=skipped, all_candidates_outside_active_inputs=outside,
                annotation_status='user candidate boxes; assistant reference hypotheses; physical identity not independently confirmed',
                primary_cohort='frontal_reference_hypothesis', minimum_video_clusters=config['minimum_video_clusters'],
                minimum_probability_effect=config['minimum_probability_effect'],
                multiplicity='Family size eight applies to the two primary contrasts, two operators and two trained models. Other estimates are exploratory.',
                classification_metrics=dict(macro_f1=None, ordinary_false_positive_rate=None,
                    reason='Positive candidate-intervention assay; no ordinary-glasses population or new training in this run'),
                interpretation='Effects of specified pixel interventions on frozen classifiers; not universal physical causality or a lens detector',
                independent_final_test=False, training_performed=False, nano_validation='pending')
