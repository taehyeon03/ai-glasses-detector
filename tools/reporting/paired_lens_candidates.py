"""Exploratory substitution diagnostics on the same paired-candidate images."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from camera_glasses.evaluation.lens_statistics import cluster_interval
from camera_glasses.experiments.records import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    root = Path(args.run)
    config = json.loads((root / 'config.json').read_text())
    designs = {r['sample_id']: r for r in json.loads((root / 'design.json').read_text())['records']}
    predictions = defaultdict(dict)
    for line in (root / 'predictions.jsonl').read_text().splitlines():
        r = json.loads(line)
        predictions[r['sample_id'], r['kind'], r['seed'], r['head_state']][r['operator'], r['name']] = r
    records = []
    for (sid, kind, seed, state), variants in predictions.items():
        design = designs[sid]
        if len(design['boxes']) != 2:
            continue
        base = variants['none', 'original']
        shared = dict(sample_id=sid, case_id=design['case_id'], view=design['view'],
                      kind=kind, seed=seed, head_state=state,
                      reference_camera_index=design['reference_camera_index'])
        for operator in config['operators']:
            a, b, joint = (variants[operator, name] for name in ['candidate_0', 'candidate_1', 'joint'])
            values = dict(camera_removal_drop=None,
                          margin_additivity_residual=a['margin'] + b['margin'] - joint['margin'] - base['margin'])
            camera = design['reference_camera_index']
            if camera is not None:
                values['camera_removal_drop'] = base['probability'] - [a, b][camera]['probability']
            records.append(dict(shared, operator=operator, values=values))
        camera = design['reference_camera_index']
        values = dict(swap_drop=base['probability'] - variants['transplant', 'swap']['probability'])
        if camera is not None:
            values.update(
                camera_to_other_drop=base['probability'] - variants['transplant', f'replace_{camera}_with_{1-camera}']['probability'],
                other_to_camera_gain=variants['transplant', f'replace_{1-camera}_with_{camera}']['probability'] - base['probability'])
        records.append(dict(shared, operator='transplant', values=values))
    summary = {}
    for cohort, include in [
        ('frontal_paired_candidates', lambda r: r['view'] == 'frontal_or_nearfrontal'),
        ('frontal_reference_paired', lambda r: r['view'] == 'frontal_or_nearfrontal' and r['reference_camera_index'] is not None),
    ]:
        summary[cohort] = {}
        for kind in config['models']:
            for state in ['trained', 'random_head']:
                for operator in config['operators'] + ['transplant']:
                    selected = [r for r in records if include(r) and r['kind'] == kind
                                and r['head_state'] == state and r['operator'] == operator]
                    metrics = sorted({key for r in selected for key in r['values']})
                    report = {}
                    for metric in metrics:
                        rows = [dict(r, joint_probability_drop=r['values'][metric]) for r in selected if r['values'].get(metric) is not None]
                        value = cluster_interval(rows, 'joint_drop', config)
                        value.pop('primary_family_adjusted_interval', None)
                        if metric == 'margin_additivity_residual':
                            value['unit'] = 'logit-margin interaction, not a probability or physical-causal effect'
                        report[metric] = value
                    summary[cohort][f'{kind}/{state}/{operator}'] = report
    write_json(root / 'paired-diagnostics.json', dict(
        cohorts=summary, records=records, predictions_sha256=sha256(root / 'predictions.jsonl'),
        role='Exploratory diagnostics, not a new confirmatory test or independent evidence',
        identity='Camera assignment remains conditional on product and orientation',
        interpretation='Substitution keeps patch area and destination fixed, but can change frame texture or illumination. Positive interaction is compatible with redundancy and nonlinear effects; it is not proof that the model ignores the camera.'))
    print(json.dumps(summary['frontal_reference_paired']))


if __name__ == '__main__':
    main()
