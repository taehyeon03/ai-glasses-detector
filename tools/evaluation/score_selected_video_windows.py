"""Evaluate a frozen, image-reviewed subset without dropping inference failures."""
import argparse
import json
from pathlib import Path

from camera_glasses.evaluation.video import git_state
from camera_glasses.experiments.records import sha256, write_json
from tools.evaluation.score_video_windows import score_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--predictions', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    selection = json.loads(Path(args.selection).read_text())
    datasets = [json.loads(Path(p).read_text()) for p in args.dataset]
    if any((d['fps'], d['window_seconds'], d['required_frames']) != (5, 2, 10) for d in datasets):
        raise ValueError('All inputs must use the same 5-fps, two-second protocol')
    windows = [w for d in datasets for w in d['windows']]
    ids = [w['inspection_id'] for w in windows]
    if len(ids) != len(set(ids)):
        raise ValueError('Dataset windows overlap')
    chosen = selection['inspection_ids']
    if len(chosen) != len(set(chosen)) or set(chosen) - set(ids):
        raise ValueError('Selection has duplicate or unknown windows')
    selected = [w for w in windows if w['inspection_id'] in chosen]
    if any(abs(w['end'] - w['start'] - 2) > 1e-6 for w in selected):
        raise ValueError('Selection includes a short tail')
    frames = [f for d in datasets for f in d['frames']]
    if len({f['frame_id'] for f in frames}) != len(frames):
        raise ValueError('Dataset frame IDs overlap')
    wanted = {key for w in selected for key in w['frames']}
    data = dict(fps=5, window_seconds=2, required_frames=10,
                windows=selected, frames=[f for f in frames if f['frame_id'] in wanted],
                label_status=selection['label_status'])
    predictions = [json.loads(line) for path in args.predictions
                   for line in Path(path).read_text().splitlines() if line.strip()]
    # Validate every supplied prediction, including the excluded windows.
    # Inference failure never changes membership in the visual selection.
    all_data = dict(data, windows=windows, frames=frames)
    score_dataset(all_data, predictions)
    report = score_dataset(data, [r for r in predictions if r['frame_id'] in wanted])
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'report.json', report)
    write_json(root / 'provenance.json', dict(
        selection_sha256=sha256(args.selection),
        datasets={p: sha256(p) for p in args.dataset},
        predictions={p: sha256(p) for p in args.predictions},
        selection=selection, **git_state()))
    print(json.dumps(dict(n_windows=report['n_windows'],
                          confusion=report['confusion_with_abstentions'],
                          decided_metrics=report['decided_metrics'])))


if __name__ == '__main__':
    main()
