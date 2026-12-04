"""Pick a model from two numbers measured on different material: false alarms and camera-glasses recall.

False alarms come from N1, the 998 ordinary-glasses frames that the Nano camera recorded live on 2026-12-03.
Recall comes from the AI-generated wearing videos (all camera glasses), split by person role.
The 60 real camera-glasses frames (P1) are listed for context.

Input:
  --comparison DIR      model comparison frame logs: rows of set N1, P1 and validation
  --generated DIR ...   frame logs of the generated videos (one or more scoring runs)
  --manifest FILE       data_manifests/video/generated_wearing_20261204.json
  --out DIR
τ is the lowest threshold whose synthetic validation FPR is at most 5% (threshold_at_fpr).
Nothing is chosen on N1 or on the generated videos.
A frame without a score counts as 'ordinary glasses' in both directions.
Alarms use TemporalVote (7 of 10) at the same threshold as the frames.
N1 alarm events count the changes into the camera_glasses state.
Output: OUT/live-fpr-and-generated-recall.json and .md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from pipeline.decision import TemporalVote
from tools.reporting.model_comparison_report import load, threshold_at_fpr

PERSON_ROLES = ('validation_seen_person', 'test_unseen_person')


def positive_rate(rows, threshold):
    return sum(r['score'] is not None and r['score'] >= threshold for r in rows) / len(rows) if rows else None


def vote_states(rows, threshold):
    vote = TemporalVote(threshold=threshold)
    return [vote.update(r['score'], r['t'])['state'] for r in sorted(rows, key=lambda r: r['t'])]


def alarm_events(rows, threshold):
    states = vote_states(rows, threshold)
    return sum(s == 'camera_glasses' and (i == 0 or states[i - 1] != 'camera_glasses') for i, s in enumerate(states))


def reference_log(folder, model):
    path = Path(folder) / f'{model}.csv'
    return path if path.exists() else Path(folder) / f"{model.split('-')[0]}.csv"


def at(threshold, n1, by_role, videos_by_role, p1):
    n1_by_clip = defaultdict(list)
    for r in n1:
        n1_by_clip[r['clip_id']].append(r)
    out = dict(threshold=threshold, n1_fpr=positive_rate(n1, threshold),
               n1_alarm_events=sum(alarm_events(g, threshold) for g in n1_by_clip.values()),
               real_p1_recall=positive_rate(p1, threshold))
    for role in PERSON_ROLES:
        groups = videos_by_role[role]
        out[role] = dict(recall=positive_rate(by_role[role], threshold),
                         videos_alarmed=sum(alarm_events(g, threshold) > 0 for g in groups.values()), videos=len(groups))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--comparison', required=True)
    parser.add_argument('--generated', required=True, nargs='+')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    videos = {Path(v['video']).stem: v for v in json.loads(Path(args.manifest).read_text())['videos']}
    models = sorted({p.stem for folder in args.generated for p in Path(folder).glob('*.csv')})
    results = {}
    for model in models:
        logs = [Path(folder) / f'{model}.csv' for folder in args.generated]
        reference = reference_log(args.comparison, model)
        if not reference.exists() or not all(p.exists() for p in logs):
            results[model] = dict(error='missing log: ' + ', '.join(str(p) for p in [reference, *logs] if not p.exists()))
            continue
        comparison = load(reference)
        tau = threshold_at_fpr([r for r in comparison if r['set'] == 'validation'])
        n1 = [r for r in comparison if r['set'] == 'N1']
        p1 = [r for r in comparison if r['set'] == 'P1']
        generated = [r for p in logs for r in load(p)]
        by_role, videos_by_role = defaultdict(list), {role: defaultdict(list) for role in PERSON_ROLES}
        for r in generated:
            role = videos[r['clip_id']]['role']
            by_role[role].append(r)
            videos_by_role[role][r['clip_id']].append(r)
        results[model] = dict(tau=tau, n1_frames=len(n1), n1_without_score=sum(r['score'] is None for r in n1),
                              generated_frames=len(generated), generated_without_score=sum(r['score'] is None for r in generated),
                              people={role: sorted({videos[c]['person_group'] for c in videos_by_role[role]}) for role in PERSON_ROLES},
                              at_05=at(.5, n1, by_role, videos_by_role, p1),
                              at_tau=None if tau is None else at(tau, n1, by_role, videos_by_role, p1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'live-fpr-and-generated-recall.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
    pct = lambda v: '' if v is None else f'{v:.1%}'
    lines = []
    for key, title in (('at_05', '임계값 0.5'), ('at_tau', '임계값 τ (합성 validation FPR 5%)')):
        lines += [f'## {title}', '',
                  '| 모델 | 임계값 | N1 오탐률 | N1 경보 횟수 | 생성 재현율 (본 적 있는 사람) | 경보 영상 | 생성 재현율 (처음 보는 사람) | 경보 영상 | 실제 P1 재현율 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for model, r in results.items():
            if 'error' in r:
                lines.append(f"| {model} | {r['error']} ||||||||")
                continue
            m = r[key]
            if m is None:
                lines.append(f'| {model} | τ 없음 ||||||||')
                continue
            seen, unseen = m['validation_seen_person'], m['test_unseen_person']
            lines.append(f"| {model} | {m['threshold']:.3g} | {pct(m['n1_fpr'])} | {m['n1_alarm_events']} | {pct(seen['recall'])} | "
                         f"{seen['videos_alarmed']}/{seen['videos']} | {pct(unseen['recall'])} | {unseen['videos_alarmed']}/{unseen['videos']} | "
                         f"{pct(m['real_p1_recall'])} |")
        lines.append('')
    (out / 'live-fpr-and-generated-recall.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
