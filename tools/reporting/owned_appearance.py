"""Compare appearance interventions against both classes at fixed thresholds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from camera_glasses.experiments.records import sha256, write_json
from tools.evaluation.owned_appearance import OPERATORS
from tools.experiments.validate_run import validate


def comparison(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['group'] == 'all' or row['operator'] == 'original':
            groups[row['kind'], row['seed'], row['operator']].append(row)
    output = []
    for (kind, seed, operator), values in sorted(groups.items()):
        videos = defaultdict(list)
        for row in values:
            videos[row['case_id']].append(row)
        scores = [(frames[0]['label'], float(np.mean([r['probability'] for r in frames]))) for frames in videos.values()]
        positive = [p for y, p in scores if y == 1]
        negative = [p for y, p in scores if y == 0]
        auc = float(np.mean([float(a > b) + .5 * (a == b) for a in positive for b in negative])) if positive and negative else None
        cm = np.zeros((2, 2), int)
        for row in values:
            cm[row['label'], int(row['probability'] >= .5)] += 1
        drops = {label: float(np.mean([np.mean([r['camera_probability_drop'] for r in frames])
                    for frames in videos.values() if frames[0]['label'] == label]))
                 for label in (0, 1) if any(f[0]['label'] == label for f in videos.values())}
        output.append(dict(kind=kind, seed=seed, operator=operator, frame_confusion_matrix=cm.tolist(),
            n_frames=len(values), n_videos=len(videos), camera_recall=float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else None,
            false_positive_rate=float(cm[0, 1] / cm[0].sum()) if cm[0].sum() else None,
            video_mean_score_auc=auc, video_weighted_camera_probability_drop_by_label=drops,
            camera_minus_ordinary_drop=drops.get(1, 0) - drops.get(0, 0) if len(drops) == 2 else None))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run, output = Path(args.run), Path(args.output)
    verification = validate(run)
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (run / 'predictions.jsonl').read_text().splitlines()]
    results = comparison(rows)
    grouped = defaultdict(list)
    for row in results:
        grouped[row['kind'], row['operator']].append(row)
    aggregate = []
    for (kind, operator), values in sorted(grouped.items()):
        row = dict(kind=kind, operator=operator)
        for metric in ('camera_recall', 'false_positive_rate', 'video_mean_score_auc', 'camera_minus_ordinary_drop'):
            data = [v[metric] for v in values if v[metric] is not None]
            row[metric] = dict(mean=float(np.mean(data)), min=float(min(data)), max=float(max(data))) if data else None
        aggregate.append(row)
    write_json(output / 'class-comparison.json', dict(seed_records=results, seed_aggregate=aggregate,
        predictions_sha256=sha256(run / 'predictions.jsonl'), validation=verification,
        threshold=.5, no_threshold_selection=True, product_independent=False,
        interpretation='Frame metrics on available local-geometry subset. Video-mean AUC is exploratory, not EMA or independent-product performance. A common score shift is not by itself evidence of useful class discrimination.'))
    print(json.dumps(aggregate, indent=2))


if __name__ == '__main__':
    main()
