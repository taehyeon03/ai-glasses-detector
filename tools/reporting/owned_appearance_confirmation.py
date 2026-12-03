"""Check appearance effects on previously permitted real development footage."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from camera_glasses.experiments.records import metrics, sha256, write_json
from tools.experiments.validate_run import validate
from tools.reporting.product_disjoint_appearance import binary_auc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run, output = Path(args.run), Path(args.output)
    verification = validate(run)
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (run / 'predictions.jsonl').read_text().splitlines()]
    config = json.loads((run / 'config.json').read_text())
    results = {}
    for kind in config['models']:
        for operator in ['original'] + config['appearance_operators']:
            measurements = []
            for seed in config['seeds']:
                selected = [r for r in rows if r['kind'] == kind and r['seed'] == seed and r['operator'] == operator and (r['group'] == 'all' or operator == 'original')]
                videos = defaultdict(list)
                for row in selected:
                    videos[row['case_id']].append(row)
                actual = [r['label'] for r in selected]
                probabilities = [r['probability'] for r in selected]
                pred = [int(p >= .5) for p in probabilities]
                loss = float(np.mean([-np.log(max(p if y else 1-p, 1e-12)) for y, p in zip(actual, probabilities)]))
                video_scores = [(items[0]['label'], float(np.mean([r['probability'] for r in items]))) for items in videos.values()]
                accuracy_by_label = {label: [np.mean([int(r['probability'] >= .5) == r['label'] for r in items]) for items in videos.values() if items[0]['label'] == label] for label in (0, 1)}
                measurements.append(dict(seed=seed, **metrics(actual, pred, loss),
                    frame_auc=binary_auc(actual, probabilities),
                    video_mean_score_auc=binary_auc([y for y, _ in video_scores], [p for _, p in video_scores]),
                    video_balanced_accuracy=float(np.mean([np.mean(values) for values in accuracy_by_label.values()])),
                    n_videos=len(videos)))
            names = ('macro_f1', 'camera_recall', 'false_positive_rate', 'frame_auc', 'video_mean_score_auc', 'video_balanced_accuracy')
            results[kind + '/' + operator] = dict(by_seed=measurements,
                mean={name: float(np.mean([r[name] for r in measurements])) for name in names})
    write_json(output / 'comparison.json', dict(results=results, validation=verification,
        predictions_sha256=sha256(run / 'predictions.jsonl'), independent_final_test=False,
        physical_component_claim_supported=False, video_is_not_product=True,
        interpretation='Previously used real development frames; known products and people repeat; no population confidence claim'))
    print(json.dumps({key: value['mean'] for key, value in results.items()}, indent=2))


if __name__ == '__main__':
    main()
