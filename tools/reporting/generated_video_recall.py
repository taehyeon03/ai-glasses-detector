"""Camera-glasses recall of every compared model on the AI-generated wearing videos.

Input:
  --logs DIR        frame logs written by tools.evaluation.score_comparison_frames on the generated videos
  --reference DIR   the model comparison frame logs; their 'validation' rows give each model's τ
  --manifest FILE   data_manifests/video/generated_wearing_20261204.json (person, product and role per video)
τ is the lowest threshold whose synthetic validation FPR is at most 5%, as in model_comparison_report.
Nothing is chosen on the generated videos. They hold only camera glasses, so no FPR is computed here.
Roles: 'validation_seen_person' (the person is in the training data) and 'test_unseen_person'.
Output: OUT/generated-video-recall.json and OUT/generated-video-recall.md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from pipeline.decision import TemporalVote
from tools.reporting.model_comparison_report import load, threshold_at_fpr


def recall(rows, threshold):
    return sum(r['score'] is not None and r['score'] >= threshold for r in rows) / len(rows) if rows else None


def alarmed(rows):
    vote = TemporalVote(threshold=.5)
    return any(vote.update(r['score'], r['t'])['state'] == 'camera_glasses' for r in sorted(rows, key=lambda r: r['t']))


def summarize(rows, tau):
    return dict(frames=len(rows), without_score=sum(r['score'] is None for r in rows),
                recall_at_05=recall(rows, .5), recall_at_tau=recall(rows, tau) if tau is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--logs', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    videos = {Path(v['video']).stem: v for v in json.loads(Path(args.manifest).read_text())['videos']}
    results = {}
    for log in sorted(Path(args.logs).glob('*.csv')):
        model = log.stem
        reference = Path(args.reference) / log.name
        if not reference.exists():  # the first comparison logs are named by plan ID only, e.g. M0.csv
            reference = Path(args.reference) / f"{model.split('-')[0]}.csv"
        if not reference.exists():
            results[model] = dict(error='no reference log for τ')
            continue
        tau = threshold_at_fpr([r for r in load(reference) if r['set'] == 'validation'])
        rows = load(log)
        by_video = defaultdict(list)
        for row in rows:
            by_video[row['clip_id']].append(row)
        per_video = {}
        for name, group in sorted(by_video.items()):
            per_video[name] = dict(summarize(group, tau), alarm=alarmed(group), person_group=videos[name]['person_group'],
                                   role=videos[name]['role'], product=videos[name]['product'])
        roles = {}
        for role in ('validation_seen_person', 'test_unseen_person'):
            group = [r for r in rows if videos[r['clip_id']]['role'] == role]
            names = [n for n, v in per_video.items() if v['role'] == role]
            roles[role] = dict(summarize(group, tau), videos_alarmed=f"{sum(per_video[n]['alarm'] for n in names)}/{len(names)}")
        results[model] = dict(tau_fpr5_from_synthetic_validation=tau, roles=roles, per_video=per_video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'generated-video-recall.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
    pct = lambda v: '' if v is None else f'{v:.0%}'
    lines = ['| 모델 | τ | 본 적 있는 사람: Recall@0.5 | Recall@τ | 경보 영상 | 처음 보는 사람: Recall@0.5 | Recall@τ | 경보 영상 | 점수 없는 프레임 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model, r in results.items():
        if 'error' in r:
            lines.append(f'| {model} | {r["error"]} |||||||')
            continue
        seen, unseen = r['roles']['validation_seen_person'], r['roles']['test_unseen_person']
        tau = r['tau_fpr5_from_synthetic_validation']
        lines.append(f"| {model} | {'' if tau is None else f'{tau:.3g}'} | {pct(seen['recall_at_05'])} | {pct(seen['recall_at_tau'])} | {seen['videos_alarmed']} | "
                     f"{pct(unseen['recall_at_05'])} | {pct(unseen['recall_at_tau'])} | {unseen['videos_alarmed']} | "
                     f"{seen['without_score'] + unseen['without_score']}/{seen['frames'] + unseen['frames']} |")
    (out / 'generated-video-recall.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
