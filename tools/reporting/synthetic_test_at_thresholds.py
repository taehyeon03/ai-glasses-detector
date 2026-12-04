"""Report the synthetic test split of every model at the three operating points of the common standard.

The three thresholds are 0.5, τ_synthetic (synthetic validation FPR 5%) and τ_NV (Nano ordinary-glasses
validation FPR 5%, evaluation_standard.md section 1.7). Both τ were set before this script runs and
without the test split, so the test split is still evaluated once per threshold and chooses nothing.
Scores come from each run's test-predictions.jsonl (field camera_probability, truth 1 = camera glasses).
These are the scores of the training pipeline; a Nano bundle with a different crop (for example the
zoom2 input of M2) can score the same image differently.
Input:  --common experiments/model_comparison_plan/results/common-standard-20261204.json
        --runs   folder that holds the run folders named in the common JSON
Output: --out    synthetic-test-at-thresholds.json
"""
import argparse
import json
from pathlib import Path


def metrics(rows, threshold):
    if threshold is None:
        return None
    tp = sum(r['truth'] == 1 and r['score'] is not None and r['score'] >= threshold for r in rows)
    fp = sum(r['truth'] == 0 and r['score'] is not None and r['score'] >= threshold for r in rows)
    pos, neg = sum(r['truth'] == 1 for r in rows), sum(r['truth'] == 0 for r in rows)
    fn, tn = pos - tp, neg - fp

    def f1(t, f_pos, f_neg):
        return 2 * t / (2 * t + f_pos + f_neg) if t else 0.

    return dict(threshold=threshold, false_positive_rate=fp / neg, camera_recall=tp / pos,
                macro_f1=(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
                confusion_matrix=[[tn, fp], [fn, tp]], class_order=['ordinary_glasses', 'camera_glasses'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--common', required=True)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    models = json.loads(Path(args.common).read_text())['models']
    results = {}
    for model_id, r in models.items():
        path = Path(args.runs) / str(r.get('run')) / 'test-predictions.jsonl'
        if not r.get('run') or not path.exists():
            results[model_id] = dict(error='no test-predictions.jsonl for run %s' % r.get('run'))
            continue
        rows = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows.append(dict(truth=int(row['truth']), score=row.get('camera_probability')))
        tau_nv = (r.get('nv') or {}).get('tau_nv')
        results[model_id] = dict(run=r['run'], frames=len(rows), at_05=metrics(rows, .5),
                                 at_tau_synthetic=metrics(rows, r.get('tau')), at_tau_nv=metrics(rows, tau_nv))
    Path(args.out).write_text(json.dumps(results, indent=1) + '\n')
    for model_id, r in results.items():
        if 'error' in r:
            print(model_id, r['error'])
            continue
        print(model_id, *['%s FPR %.1f%% R %.1f%%' % (k, 100 * r[k]['false_positive_rate'], 100 * r[k]['camera_recall'])
                          for k in ('at_05', 'at_tau_synthetic', 'at_tau_nv') if r[k]])


if __name__ == '__main__':
    main()
