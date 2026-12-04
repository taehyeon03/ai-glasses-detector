"""Fill the result tables of the model cards from one JSON of common-standard numbers.

Input:  experiments/model_comparison_plan/results/common-standard-20261204.json
        (one entry per model ID: synthetic test, real clips, N1, generated videos, τ, parameters, Nano)
Effect: in every models/*/README.md, the lines between '<!-- RESULTS:ID -->' and '<!-- /RESULTS -->'
        are replaced by that model's table, and models/README.md gets the overview table between
        '<!-- OVERVIEW -->' and '<!-- /OVERVIEW -->'.
The standard itself is experiments/model_comparison_plan/evaluation_standard.md.
Usage: python -m tools.reporting.model_card_results [--results FILE]
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N0, N1, P1, NV = 105, 998, 60, 1000  # frames of the real sets in the common standard


def pct(v):
    return 'pending' if v is None else f'{v:.1%}'


def wilson(rate, n, z=1.96):
    """95% Wilson interval of a proportion measured on n frames; the count is rate * n rounded."""
    if rate is None:
        return None
    k = round(rate * n)
    p, denom = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / denom
    return max(0., centre - half), min(1., centre + half)


def pct_ci(rate, n):
    """Rate with its 95% Wilson interval, e.g. '90.0% [79.9–95.3]'."""
    ci = wilson(rate, n)
    return 'pending' if ci is None else f'{rate:.1%} [{ci[0] * 100:.1f}–{ci[1] * 100:.1f}]'


def num(v, form='{:.0f}'):
    return 'pending' if v is None else form.format(v)


def nano_rows(n):
    if not n or n.get('state') != 'completed':
        reason = (n or {}).get('reason', 'pending')
        return [('Nano 측정', reason)]
    temps = n.get('temperature_max_c') or {}
    return [
        ('Nano 프레임당 지연 p50 / p95', f"{num(n['pipeline_p50_ms'])} / {num(n['pipeline_p95_ms'])} ms"),
        ('Nano 검출 / 분류 p50', f"{num(n.get('detector_p50_ms'))} / {num(n.get('classifier_p50_ms'))} ms"),
        ('Nano 처리량', f"{n['throughput_fps']:.2f}장/초"),
        ('Nano 프로세스 최대 RSS', f"{num(n['process_peak_rss_mb'])} MB"),
        ('Nano 보드 RAM 최대 (서비스 정지)', f"{num(n['board_ram_max_mb'])} MB"),
        ('Nano CPU 최고 온도', f"{num(temps.get('CPU'), '{:.1f}')} °C"),
        ('Nano 평균 전력 (측정 중 / 대기)', f"{num(n.get('power_busy_mw') and n['power_busy_mw'] / 1000, '{:.2f}')} / "
                                       f"{num(n.get('power_idle_mw') and n['power_idle_mw'] / 1000, '{:.2f}')} W"),
        ('Nano 프레임당 에너지', f"{num(n.get('energy_per_frame_j'), '{:.2f}')} J"),
        ('Nano 실행 ID', n.get('run_id', '')),
    ]


def nv_rows(v):
    """NV: the Nano ordinary-glasses validation frames (evaluation_standard.md 1.7). Only NV sets τ_NV."""
    if not v:
        return [('NV 일반 안경 검증 (1,000장)', 'pending')]
    a, b = v['at_05'], v['at_tau_nv'] or {}
    return [
        ('NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간',
         f"{pct_ci(a['nv_fpr'], NV)} · {a['nv_alarm_events']}회 · {pct(a['nv_alarm_time_share'])}"),
        ('τ_NV (NV FPR 5%)', num(v['tau_nv'], '{:.3g}')),
        ('τ_NV에서 N0 FPR / N1 FPR · 경보 시간', f"{pct(b.get('n0_fpr'))} / {pct(b.get('n1_fpr'))} · {pct(b.get('n1_alarm_time_share'))}"),
        ('τ_NV에서 P1 Recall · 경보 클립', f"{pct(b.get('real_p1_recall'))} · {b.get('p1_clips_alarmed')}/4"),
        ('τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람)',
         f"{pct((b.get('validation_seen_person') or {}).get('recall'))} / {pct((b.get('test_unseen_person') or {}).get('recall'))}"),
    ]


def synthetic_rows(v):
    """The synthetic test split at the three thresholds (tools.reporting.synthetic_test_at_thresholds)."""
    if not v:
        return [('합성 test FPR / Recall (τ 합성 · τ_NV)', 'pending')]
    cell = lambda m: 'pending' if not m else f"{pct(m['false_positive_rate'])} / {pct(m['camera_recall'])}"
    return [('합성 test FPR / Recall @ τ 합성', cell(v['at_tau_synthetic'])),
            ('합성 test FPR / Recall @ τ_NV', cell(v['at_tau_nv']))]


def table(model_id, r):
    s, real, g = r.get('synthetic_test') or {}, r['real'], r.get('generated') or {}
    rows = [
        ('기준 이름', r['name']),
        ('합성 test macro-F1 / FPR / Recall (0.5)',
         'pending' if not s else f"{s['macro_f1']:.3f} / {pct(s['false_positive_rate'])} / {pct(s['camera_recall'])}"),
        ('실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간]', pct_ci(real['n0_fpr'], N0)),
        ('Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간]', f"{pct_ci(real['n1_fpr'], N1)} · 경보 {real['n1_alarms']}회"),
        ('실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간]', f"{pct_ci(real['p1_recall'], P1)} · 경보 클립 {real['p1_clips_alarmed']}/4"),
        ('실제 AUROC (P1 대 N0+N1)', num(real['real_auroc'], '{:.3f}')),
        ('점수 없는 프레임 (N0+N1+P1 1,163장)', str(real['no_score'])),
        ('생성 영상 Recall@0.5 (김태현 / 처음 보는 사람)', f"{pct(g.get('seen'))} / {pct(g.get('unseen'))}"),
        ('τ (합성 validation FPR 5%)', num(r['tau'], '{:.3g}')),
        ('τ에서 N1 FPR / P1 Recall', f"{pct(real['n1_fpr_tau'])} / {pct(real['p1_recall_tau'])}"),
    ] + nv_rows(r.get('nv')) + synthetic_rows(r.get('synthetic_test_at')) + [
        ('파라미터 (검출기 포함)', num(r.get('parameters') and r['parameters'] / 1e6, '{:.2f}M')),
        ('ONNX 파일 크기 (검출기 포함)', num(r.get('file_bytes') and r['file_bytes'] / 1e6, '{:.0f} MB')),
    ] + nano_rows(r.get('nano'))
    lines = [f'공통 기준 결과 ({model_id})', '', '| 항목 | 값 |', '|---|---|']
    lines += [f'| {k} | {v} |' for k, v in rows]
    lines += ['', '구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.',
              '같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.']
    return '\n'.join(lines)


def nv_cell(v):
    return 'pending' if not v else f"{pct(v['at_05']['nv_fpr'])} · {v['at_05']['nv_alarm_events']}"


def overview(results):
    lines = ['| ID | 모델 | 파라미터 | N0 FPR | N1 FPR · 경보 | NV FPR · 경보 | P1 Recall [95% 구간] · 경보 클립 | 생성 Recall (처음 보는 사람) | 합성 test F1 | Nano p50 | Nano 처리량 | Nano RSS | 설명 |',
             '|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|']
    for model_id, r in results.items():
        real, n, s = r['real'], r.get('nano') or {}, r.get('synthetic_test') or {}
        done = n.get('state') == 'completed'
        lines.append(f"| {model_id} | {r['title']} | {num(r.get('parameters') and r['parameters'] / 1e6, '{:.1f}M')} | {pct(real['n0_fpr'])} | "
                     f"{pct(real['n1_fpr'])} · {real['n1_alarms']} | {nv_cell(r.get('nv'))} | {pct_ci(real['p1_recall'], P1)} · {real['p1_clips_alarmed']}/4 | "
                     f"{pct((r.get('generated') or {}).get('unseen'))} | {num(s.get('macro_f1'), '{:.3f}')} | "
                     f"{num(n.get('pipeline_p50_ms')) + ' ms' if done else n.get('reason', 'pending')} | "
                     f"{num(n.get('throughput_fps'), '{:.2f}') if done else ''} | {num(n.get('process_peak_rss_mb')) + ' MB' if done else ''} | "
                     f"[카드]({r['card']}) |")
    return '\n'.join(lines)


def replace_block(text, start, end, body):
    # markers count only on a line of their own, so that a sentence which quotes a marker is never replaced
    pattern = re.compile(r'^' + re.escape(start) + r'$.*?^' + re.escape(end) + r'$', re.S | re.M)
    if not pattern.search(text):
        return text, False
    return pattern.sub(lambda _: f'{start}\n{body}\n{end}', text), True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', default=str(ROOT / 'experiments/model_comparison_plan/results/common-standard-20261204.json'))
    args = parser.parse_args()
    results = json.loads(Path(args.results).read_text())['models']
    filled = set()
    for card in sorted((ROOT / 'models').glob('*/README.md')):
        text = card.read_text()
        for model_id, r in results.items():
            text, hit = replace_block(text, f'<!-- RESULTS:{model_id} -->', '<!-- /RESULTS -->', table(model_id, r))
            if hit:
                filled.add(model_id)
        card.write_text(text)
    index = ROOT / 'models/README.md'
    text, hit = replace_block(index.read_text(), '<!-- OVERVIEW -->', '<!-- /OVERVIEW -->', overview(results))
    index.write_text(text)
    missing = sorted(set(results) - filled)
    print('filled', sorted(filled), 'overview', hit, 'no card block', missing)


if __name__ == '__main__':
    main()
