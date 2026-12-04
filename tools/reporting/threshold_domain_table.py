"""Write one table per model: each threshold (0.5, τ synthetic, τ_NV) against every evaluation set.

A τ is chosen on one domain only: τ synthetic on the synthetic validation split, τ_NV on the Nano ordinary
glasses NV. The table shows each τ on both domains, so that a τ which only works on its own domain is visible.
Input:  --common  experiments/model_comparison_plan/results/common-standard-20261204.json
        --nv      experiments/model_comparison_plan/results/nv-threshold-20261204/nv-threshold.json
Output: --out     Markdown file
"""
import argparse
import json
from pathlib import Path

ORDER = ['M4', 'M6', 'M0', 'M0r', 'M1', 'A1', 'M2', 'M3', 'Y2', 'C2']


def pct(v):
    return '—' if v is None else f'{v:.1%}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--common', required=True)
    parser.add_argument('--nv', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    models = json.loads(Path(args.common).read_text())['models']
    nv = json.loads(Path(args.nv).read_text())
    lines = ['# 임계값을 정한 영역과 평가 영역의 교차표', '',
             '이 표는 `tools.reporting.threshold_domain_table`이 만든다. 손으로 고치지 않는다.', '',
             '- 0.5는 학습 전에 정한 기본 임계값이다.',
             '- τ 합성은 합성 validation에서 FPR 5%가 되도록 정했다.',
             '- τ_NV는 Nano로 찍은 일반 안경 NV(김찬영, 1,000장)에서 FPR 5%가 되도록 정했다.',
             '- 굵은 칸은 그 τ를 정한 자료다. 그 칸의 FPR은 정의상 약 5%이므로 성능으로 읽지 않는다.',
             '- 합성 test 점수는 학습 파이프라인의 점수다. Nano 번들의 crop이 다르면(M2의 zoom2 등) 점수가 다를 수 있다.',
             '- 실제 카메라 안경 P1은 60장(클립 4개)뿐이다. 생성 영상은 실제 촬영이 아니다.', '']
    for model_id in ORDER:
        m = models[model_id]
        st = m.get('synthetic_test_at') or {}
        v = nv.get(m['name'], {})
        lines += [f"## {model_id} · {m['title']}", '',
                  '| 임계값 | 값 | 합성 test FPR / Recall | NV FPR · 경보 시간 | N0 FPR | N1 FPR · 경보 시간 | P1 Recall · 경보 클립 | 생성 Recall (처음 보는 사람) |',
                  '|---|---:|---|---|---:|---|---|---:|']
        for key, name, own in (('at_05', '0.5', None), ('at_tau_synthetic', 'τ 합성', 'synthetic'), ('at_tau_nv', 'τ_NV', 'nv')):
            r, s = v.get(key), st.get(key)
            if not r:
                lines.append(f'| {name} | 없음 |||||||')
                continue
            syn = '—' if not s else f"{pct(s['false_positive_rate'])} / {pct(s['camera_recall'])}"
            nvc = f"{pct(r['nv_fpr'])} · {pct(r['nv_alarm_time_share'])}"
            if own == 'nv':
                nvc = f'**{nvc}**'
            threshold = f"{r['threshold']:.3g}" + (' (합성 validation에서 정함)' if own == 'synthetic' else '')
            lines.append(f"| {name} | {threshold} | {syn} | {nvc} | {pct(r['n0_fpr'])} | "
                         f"{pct(r['n1_fpr'])} · {pct(r['n1_alarm_time_share'])} | {pct(r['real_p1_recall'])} · {r['p1_clips_alarmed']}/4 | "
                         f"{pct(r['test_unseen_person']['recall'])} |")
        lines.append('')
    Path(args.out).write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
