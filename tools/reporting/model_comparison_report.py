"""Compute the evaluation table of 모델비교_실험계획_평가기준표.pdf from per-frame CSV logs.

Usage: python -m tools.reporting.model_comparison_report --logs DIR --out DIR [--nano JSON]

Every *.csv in DIR is one model's frame log from tools/evaluation/score_comparison_frames.py.
Rows whose set is 'validation' choose τ, the lowest threshold whose validation FPR is at most 5%.
All other rows are test rows. The test rows are never used to choose τ.

Sections:
  A frame metrics: FPR@0.5, Recall@0.5, Recall@FPR5%, AUROC, negative p99, positive median
  B alarm metrics: false alarms per minute on negative sets, clip detection k/n, seconds to first alarm
  C detection stage: frames without a glasses box or landmarks
  D Jetson Nano efficiency: read from --nano when measured; otherwise "pending"
Frames without a score count as misses for Recall and as non-alarms for FPR, and are reported separately.
The alarm rule is the deployed TemporalVote: at least 7 camera frames among the last 10 scored frames.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline.decision import TemporalVote


def load(path):
    rows = list(csv.DictReader(Path(path).open()))
    for row in rows:
        row['label'] = int(row['label'])
        row['score'] = float(row['score']) if row['score'] != '' else None
        row['t'] = float(row['t'])
        row['glasses_found'] = int(row['glasses_found'])
        for key in ('t_pre_ms', 't_det_ms', 't_cls_ms', 't_total_ms'):
            row[key] = float(row[key]) if row[key] not in ('', 'None') else None
    return rows


def auroc(positive, negative):
    if not positive or not negative:
        return None
    values = np.concatenate([positive, negative])
    ranks = values.argsort().argsort() + 1.
    # Average the ranks of tied scores.
    for value in np.unique(values):
        tied = values == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def threshold_at_fpr(rows, target=.05):
    total = sum(r['label'] == 0 for r in rows)
    negative = np.sort([r['score'] for r in rows if r['label'] == 0 and r['score'] is not None])
    if total == 0:
        return None
    # A frame alarms when score >= τ. A frame without a score never alarms but counts in the FPR denominator.
    # Choose the smallest τ that keeps FPR <= target.
    allowed = int(math.floor(target * total))
    if allowed >= len(negative):
        return 0.
    return float(np.nextafter(negative[len(negative) - allowed - 1], np.inf))


def frame_metrics(rows, tau):
    positive = [r for r in rows if r['label'] == 1]
    negative = [r for r in rows if r['label'] == 0]

    def rate(group, threshold):
        return sum(r['score'] is not None and r['score'] >= threshold for r in group) / len(group) if group else None

    pos_scores = [r['score'] for r in positive if r['score'] is not None]
    neg_scores = [r['score'] for r in negative if r['score'] is not None]
    return dict(n_positive_frames=len(positive), n_negative_frames=len(negative),
                positive_frames_without_score=sum(r['score'] is None for r in positive),
                negative_frames_without_score=sum(r['score'] is None for r in negative),
                fpr_at_05=rate(negative, .5), recall_at_05=rate(positive, .5),
                tau_fpr5_from_validation=tau, recall_at_fpr5=rate(positive, tau) if tau is not None else None,
                test_fpr_at_tau=rate(negative, tau) if tau is not None else None,
                auroc_scored_frames=auroc(pos_scores, neg_scores),
                negative_score_p99=float(np.percentile(neg_scores, 99)) if neg_scores else None,
                positive_score_median=float(np.median(pos_scores)) if pos_scores else None)


def alarm_metrics(rows, threshold=.5):
    clips = defaultdict(list)
    for row in rows:
        clips[(row['set'], row['clip_id'])].append(row)
    per_clip, negative_alarms, negative_seconds, detected, positive_clips, delays = {}, 0, 0., 0, 0, []
    for (set_name, clip_id), frames in sorted(clips.items()):
        frames.sort(key=lambda r: r['t'])
        vote = TemporalVote(threshold=threshold)
        onsets, first, previous = 0, None, None
        for row in frames:
            state = vote.update(row['score'], row['t'])['state']
            if state == 'camera_glasses' and previous != 'camera_glasses':
                onsets += 1
                first = row['t'] - frames[0]['t'] if first is None else first
            previous = state
        # A sampled clip lasts one frame interval longer than its last timestamp.
        step = (frames[-1]['t'] - frames[0]['t']) / max(1, len(frames) - 1)
        duration = frames[-1]['t'] - frames[0]['t'] + step
        label = frames[0]['label']
        per_clip[f'{set_name}/{clip_id}'] = dict(label=label, alarm_onsets=onsets, first_alarm_seconds=first, seconds=duration)
        if label == 0:
            negative_alarms += onsets
            negative_seconds += duration
        else:
            positive_clips += 1
            detected += first is not None
            if first is not None:
                delays.append(first)
    return dict(rule='TemporalVote: alarm when at least 7 of the last 10 scored frames are >= 0.5',
                false_alarm_onsets=negative_alarms, negative_minutes=negative_seconds / 60,
                false_alarms_per_minute=negative_alarms / (negative_seconds / 60) if negative_seconds else None,
                clip_detection=f'{detected}/{positive_clips}',
                median_seconds_to_first_alarm=float(np.median(delays)) if delays else None, per_clip=per_clip)


def latency(rows):
    result = {}
    for key in ('t_pre_ms', 't_det_ms', 't_cls_ms', 't_total_ms'):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = dict(mean=float(np.mean(values)), p95=float(np.percentile(values, 95))) if values else None
    result['device'] = sorted({r['device'] for r in rows})
    return result


def fmt(value, percent=False):
    if value is None:
        return 'pending'
    return f'{value*100:.1f}%' if percent else f'{value:.3g}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--logs', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--nano', help='JSON with measured Nano latency / memory / TensorRT status per model')
    args = parser.parse_args()
    nano = json.loads(Path(args.nano).read_text()) if args.nano else {}
    by_model = defaultdict(list)
    for path in sorted(Path(args.logs).glob('*.csv')):
        for row in load(path):
            by_model[row['model']].append(row)
    report = {}
    for model, rows in sorted(by_model.items()):
        validation = [r for r in rows if r['set'] == 'validation']
        test = [r for r in rows if r['set'] != 'validation']
        tau = threshold_at_fpr(validation) if validation else None
        sets = defaultdict(list)
        for row in test:
            sets[row['set']].append(row)
        report[model] = dict(
            A=frame_metrics(test, tau),
            A_by_set={name: frame_metrics(group, tau) for name, group in sorted(sets.items())},
            B=alarm_metrics(test),
            C=dict(frames=len(test), glasses_missing_rate=sum(not r['glasses_found'] for r in test) / len(test) if test else None,
                   by_set={name: sum(not r['glasses_found'] for r in group) / len(group) for name, group in sets.items()},
                   crop_quality='pending: 50 crops per model need a person to check'),
            D=dict(pc_timings=latency(test), nano=nano.get(model, 'pending')),
            validation_frames=len(validation))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'model-comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    lines = ['| 모델 | FPR@0.5 | N1 실시간 FPR@0.5 | Recall@0.5 | Recall@FPR5% (τ) | τ에서 실제 FPR | AUROC | 음성 p99 | 양성 중앙값 | 오경보/분 | 클립 탐지 | 첫 경보(초) | 검출 실패 | Nano 전체 지연 | Nano 메모리 | TRT |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for model, r in report.items():
        a, b, c = r['A'], r['B'], r['C']
        n = r['D']['nano'] if isinstance(r['D']['nano'], dict) else {}
        tau = '' if a['tau_fpr5_from_validation'] is None else f" (τ={a['tau_fpr5_from_validation']:.3g})"
        live = r.get('A_by_set', {}).get('N1', {}).get('fpr_at_05')
        # τ is chosen on synthetic validation; the FPR it gives on the real negatives can be far above 5%.
        lines.append(f"| {model} | {fmt(a['fpr_at_05'], True)} | {fmt(live, True)} | {fmt(a['recall_at_05'], True)} | {fmt(a['recall_at_fpr5'], True)}{tau} | "
                     f"{fmt(a['test_fpr_at_tau'], True)} | "
                     f"{fmt(a['auroc_scored_frames'])} | {fmt(a['negative_score_p99'])} | {fmt(a['positive_score_median'])} | "
                     f"{fmt(b['false_alarms_per_minute'])} | {b['clip_detection']} | {fmt(b['median_seconds_to_first_alarm'])} | "
                     f"{fmt(c['glasses_missing_rate'], True)} | {n.get('total_ms_mean', 'pending')} | {n.get('peak_ram_gb', 'pending')} | {n.get('tensorrt', 'pending')} |")
    (out / 'model-comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
