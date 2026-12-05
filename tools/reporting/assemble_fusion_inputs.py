"""Gather one model's frame logs into the folder layout of tools.reporting.part_support_fusion.

Layout: comparison.csv (synthetic validation, N0, P1, N1), nv.csv, generated-set.csv, generated-kcy.csv,
and synthetic-test.csv when the model's run has test-predictions.jsonl.
Base models: names and runs come from the common-standard JSON; logs from the 2026-12-03/04 scoring folders.
Part models: --part-* give the logs directly.
The synthetic test rows are numbered in metadata order, as tools.annotation.part_labels_to_frame_log does,
so that base and part rows pair by (set, clip_id, frame_idx).
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

from tools.evaluation.score_comparison_frames import COLUMNS
from tools.reporting.live_fpr_and_generated_recall import reference_log


def test_log(predictions, rows, model, out):
    scores = {}
    for line in Path(predictions).read_text().splitlines():
        r = json.loads(line)
        scores[r['sample_id']] = r.get('camera_probability')
    with open(out, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        for index, r in enumerate(x for x in rows if x['split'] == 'test'):
            s = scores.get(r['sample_id'])
            writer.writerow(dict(model=model, set='test', clip_id=r['sample_id'], frame_idx=index, t=0., label=r['label'],
                                 score='' if s is None else s, glasses_found=int(s is not None),
                                 reason='scored' if s is not None else 'missing', device='training-pipeline'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True, help='/mnt/data/ai-glasses-research')
    parser.add_argument('--common', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--models', nargs='+', required=True, help='model ids of the common JSON, e.g. M4 M6')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    models = json.loads(Path(args.common).read_text())['models']
    rows = json.loads(Path(args.metadata).read_text())['rows']
    for model_id in args.models:
        m = models[model_id]
        name, folder = m['name'], out / model_id
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(reference_log(root / 'model-comparison-20261203/frame-logs', name), folder / 'comparison.csv')
        shutil.copyfile(root / 'runs/nv-scoring-20261204/frame-logs' / f'{name}.csv', folder / 'nv.csv')
        shutil.copyfile(root / 'runs/generated-wearing-scoring-20261204/frame-logs' / f'{name}.csv', folder / 'generated-set.csv')
        shutil.copyfile(root / 'runs/generated-wearing-scoring-kcy-20261204/frame-logs' / f'{name}.csv', folder / 'generated-kcy.csv')
        predictions = root / 'runs' / str(m.get('run')) / 'test-predictions.jsonl'
        if predictions.exists():
            test_log(predictions, rows, name, folder / 'synthetic-test.csv')
        print(model_id, name, 'synthetic test' if predictions.exists() else 'no synthetic test predictions')


if __name__ == '__main__':
    main()
