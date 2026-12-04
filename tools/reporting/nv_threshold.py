"""Set each model's τ on NV, the Nano ordinary-glasses validation frames, and report the test sets at that τ.

Rule: experiments/model_comparison_plan/evaluation_standard.md section 1.7, fixed on 2026-12-04 before NV was scored.
  - τ_NV is the lowest threshold whose frame false-positive rate on NV is at most 5%.
  - A frame without a score counts as 'ordinary glasses' (it never alarms but stays in the denominator).
  - Only NV sets τ_NV. Camera-glasses frames (real or generated) are never used to set it.
At τ_NV the script reports the test sets, which played no part in choosing τ_NV:
  N0 and N1 false-positive rate, N1 alarm events (TemporalVote 7 of 10), P1 recall and alarmed P1 clips,
  and the recall of the generated wearing videos by person role.
For comparison it also reports NV at 0.5 and at the synthetic-validation τ.
Input:
  --nv DIR           frame logs of NV (tools.evaluation.score_comparison_frames, set NV)
  --comparison DIR   model comparison frame logs (sets validation, N0, N1, P1)
  --generated DIR... frame logs of the generated wearing videos
  --manifest FILE    data_manifests/video/generated_wearing_20261204.json
  --out DIR          nv-threshold.json and nv-threshold.md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from tools.reporting.live_fpr_and_generated_recall import PERSON_ROLES, alarm_events, at, positive_rate, reference_log, vote_states
from tools.reporting.model_comparison_report import load, threshold_at_fpr

TARGET_FPR = .05


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nv', required=True)
    parser.add_argument('--comparison', required=True)
    parser.add_argument('--generated', required=True, nargs='+')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    videos = {Path(v['video']).stem: v for v in json.loads(Path(args.manifest).read_text())['videos']}
    results = {}
    for nv_log in sorted(Path(args.nv).glob('*.csv')):
        model = nv_log.stem
        reference = reference_log(args.comparison, model)
        logs = [Path(folder) / f'{model}.csv' for folder in args.generated]
        missing = [str(p) for p in [reference, *logs] if not p.exists()]
        if missing:
            results[model] = dict(error='missing log: ' + ', '.join(missing))
            continue
        nv = [r for r in load(nv_log) if r['set'] == 'NV']
        assert nv and all(r['label'] == 0 for r in nv), 'NV must hold ordinary-glasses frames only'
        by = defaultdict(list)
        for r in load(reference):
            by[r['set']].append(r)
        tau_nv = threshold_at_fpr(nv, TARGET_FPR)
        tau_synthetic = threshold_at_fpr(by['validation'], TARGET_FPR)
        by_role, videos_by_role = defaultdict(list), {role: defaultdict(list) for role in PERSON_ROLES}
        for p in logs:
            for r in load(p):
                role = videos[r['clip_id']]['role']
                by_role[role].append(r)
                videos_by_role[role][r['clip_id']].append(r)

        def report(threshold):
            out = at(threshold, by['N1'], by_role, videos_by_role, by['P1'])
            clips = defaultdict(list)
            for r in by['N0'] + by['P1']:
                clips[(r['set'], r['clip_id'])].append(r)
            alarm_share = lambda rows: (lambda s: sum(x == 'camera_glasses' for x in s) / len(s))(vote_states(rows, threshold))
            out.update(n0_fpr=positive_rate(by['N0'], threshold), nv_fpr=positive_rate(nv, threshold),
                       nv_alarm_events=alarm_events(nv, threshold), nv_alarm_time_share=alarm_share(nv),
                       n1_alarm_time_share=alarm_share(by['N1']),
                       p1_clips_alarmed=sum(alarm_events(v, threshold) > 0 for (s, _), v in clips.items() if s == 'P1'),
                       n0_clips_alarmed=sum(alarm_events(v, threshold) > 0 for (s, _), v in clips.items() if s == 'N0'))
            return out

        results[model] = dict(tau_nv=tau_nv, tau_synthetic=tau_synthetic, nv_frames=len(nv),
                              nv_without_score=sum(r['score'] is None for r in nv),
                              at_05=report(.5), at_tau_synthetic=None if tau_synthetic is None else report(tau_synthetic),
                              at_tau_nv=None if tau_nv is None else report(tau_nv))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'nv-threshold.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    pct = lambda v: '' if v is None else f'{v:.1%}'
    lines = ['# NV로 정한 τ와 그 τ에서의 테스트 결과', '',
             'τ_NV는 NV(Nano 일반 안경 검증 1,000장)에서 오탐률이 5% 이하가 되는 가장 낮은 점수다.',
             'N0, N1, P1, 생성 영상은 τ_NV를 정하는 데 쓰지 않았다.',
             '경보는 TemporalVote(최근 10장 중 7장)로 센다. "경보"는 경보 상태로 들어간 횟수이고 "경보 시간"은 경보 상태였던 프레임의 비율이다.',
             '오탐이 거의 모든 프레임에서 나면 경보 상태가 계속 이어져서 경보 횟수는 작게 나온다. 그래서 경보 시간을 함께 본다.', '']
    for key, title in (('at_05', '임계값 0.5'), ('at_tau_synthetic', '합성 validation τ'), ('at_tau_nv', 'NV τ')):
        lines += [f'## {title}', '',
                  '| 모델 | 임계값 | NV 오탐률 · 경보 · 경보 시간 | N0 오탐률 | N1 오탐률 · 경보 · 경보 시간 | P1 재현율 | P1 경보 클립 | 생성 재현율 (본 적 있는 사람) | 생성 재현율 (처음 보는 사람) |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for model, r in results.items():
            if 'error' in r:
                lines.append(f"| {model} | {r['error']} ||||||||")
                continue
            m = r[key]
            if m is None:
                lines.append(f'| {model} | 없음 ||||||||')
                continue
            lines.append(f"| {model} | {m['threshold']:.3g} | {pct(m['nv_fpr'])} · {m['nv_alarm_events']} · {pct(m['nv_alarm_time_share'])} | "
                         f"{pct(m['n0_fpr'])} | {pct(m['n1_fpr'])} · {m['n1_alarm_events']} · {pct(m['n1_alarm_time_share'])} | {pct(m['real_p1_recall'])} | {m['p1_clips_alarmed']}/4 | "
                         f"{pct(m['validation_seen_person']['recall'])} | {pct(m['test_unseen_person']['recall'])} |")
        lines.append('')
    (out / 'nv-threshold.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
