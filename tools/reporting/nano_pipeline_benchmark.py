"""Summarize hw.benchmark_pipeline_frames runs on the Jetson Nano next to parameters and accuracy.

Input:
  --results DIR      the Nano run folder (one subfolder per model with summary.json and frames.json)
  --parameters FILE  tools.reporting.onnx_parameters output
  --accuracy FILE    tools.reporting.live_fpr_and_generated_recall output (optional)
  --pc-logs DIR      model comparison frame logs, to check that the Nano scores match the PC scores (optional)
  --times FILE       times.json of the N1 frames; it maps a frame name to the PC frame index (needed with --pc-logs)
Output: OUT/nano-pipeline-benchmark.json and .md
"""
import argparse
import json
from pathlib import Path

from tools.reporting.model_comparison_report import load


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', required=True)
    parser.add_argument('--parameters', required=True)
    parser.add_argument('--accuracy')
    parser.add_argument('--pc-logs')
    parser.add_argument('--times')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    parameters = json.loads(Path(args.parameters).read_text())
    accuracy = json.loads(Path(args.accuracy).read_text()) if args.accuracy else {}
    order = sorted(json.loads(Path(args.times).read_text())) if args.times else None
    power = []
    if (Path(args.results) / 'power.csv').exists():  # root sampler of the whole run: monotonic_s, POM_5V_IN, ...
        lines = (Path(args.results) / 'power.csv').read_text().splitlines()[1:]
        power = [(float(l.split(',')[0]), int(l.split(',')[1])) for l in lines if l.count(',') >= 1]

    def window(start, end):
        inside = [mw for t, mw in power if start <= t <= end]
        return (sum(inside) / len(inside) if inside else None), (max(inside) if inside else None)
    rows = {}
    for folder in sorted(p for p in Path(args.results).iterdir() if p.is_dir()):
        status = json.loads((folder / 'status.json').read_text())
        if status.get('state') != 'completed':
            rows[folder.name] = dict(state=status.get('state'), error=status.get('error'))
            continue
        s = json.loads((folder / 'summary.json').read_text())
        if not s['power_busy']['samples'] and power and s.get('windows_monotonic_s'):
            w = s['windows_monotonic_s']
            s['power_busy']['mean_mw'], s['power_busy']['max_mw'] = window(*w['run'])
            s['power_idle']['mean_mw'], _ = window(*w['idle'])
            if s['power_busy']['mean_mw'] is not None:
                s['energy_per_frame_j'] = s['power_busy']['mean_mw'] / 1000 * (w['run'][1] - w['run'][0]) / s['frames']
        row = dict(state='completed', parameters=parameters.get(folder.name, {}).get('parameters'),
                   file_bytes=parameters.get(folder.name, {}).get('bytes'),
                   pipeline_p50_ms=s['pipeline_ms']['p50'], pipeline_p95_ms=s['pipeline_ms']['p95'],
                   detector_p50_ms=(s['detector_ms'] or {}).get('p50'), classifier_p50_ms=(s['classifier_ms'] or {}).get('p50'),
                   throughput_fps=s['throughput_fps'], load_seconds=s['load_seconds'], process_peak_rss_mb=s['process_peak_rss_mb'],
                   board_ram_max_mb=s['board']['ram_used_mb_max'], board_ram_first_mb=s['board']['ram_used_mb_first'],
                   swap_max_mb=s['board']['swap_used_mb_max'], temperature_max_c=s['board']['temperature_c_max'],
                   power_idle_mw=s['power_idle']['mean_mw'], power_busy_mw=s['power_busy']['mean_mw'],
                   power_busy_max_mw=s['power_busy']['max_mw'], energy_per_frame_j=s['energy_per_frame_j'],
                   frames=s['frames'], scored=s['scored'])
        if args.pc_logs and order:
            log = Path(args.pc_logs) / f'{folder.name}.csv'
            if not log.exists():
                log = Path(args.pc_logs) / f"{folder.name.split('-')[0]}.csv"
            if log.exists():
                pc = {int(r['frame_idx']): r['score'] for r in load(log) if r['set'] == 'N1'}
                pairs = [(f['score'], pc.get(order.index(f['frame']))) for f in json.loads((folder / 'frames.json').read_text())]
                both = [(a, b) for a, b in pairs if a is not None and b is not None]
                row['pc_parity'] = dict(frames=len(both), max_abs_difference=max(abs(a - b) for a, b in both) if both else None,
                                        decision_flips_at_05=sum((a >= .5) != (b >= .5) for a, b in both),
                                        missing_on_one_side=sum((a is None) != (b is None) for a, b in pairs))
        a = accuracy.get(folder.name, {}).get('at_05')
        if a:
            row.update(n1_fpr=a['n1_fpr'], real_p1_recall=a['real_p1_recall'], generated_unseen_recall=a['test_unseen_person']['recall'])
        rows[folder.name] = row
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'nano-pipeline-benchmark.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    pct = lambda v: '' if v is None else f'{v:.1%}'
    num = lambda v, f='{:.0f}': '' if v is None else f.format(v)
    lines = ['| 모델 | 파라미터 | 파일 | 전체 p50 / p95 | 검출 p50 | 분류 p50 | 처리량 | 프로세스 최대 RSS | 보드 RAM 최대 | CPU 최고 온도 | 평균 전력 (측정 중 / 대기) | 프레임당 에너지 | N1 오탐률 | 실제 재현율 | 생성 재현율 (처음 보는 사람) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in sorted(rows.items(), key=lambda kv: kv[1].get('pipeline_p50_ms') or 1e9):
        if r['state'] != 'completed':
            lines.append(f"| {name} | {r['state']}: {r.get('error')} ||||||||||||||")
            continue
        lines.append(f"| {name} | {num(r['parameters'] and r['parameters'] / 1e6, '{:.1f}M')} | {num(r['file_bytes'] and r['file_bytes'] / 1e6, '{:.0f} MB')} | "
                     f"{num(r['pipeline_p50_ms'])} / {num(r['pipeline_p95_ms'])} ms | {num(r['detector_p50_ms'])} | {num(r['classifier_p50_ms'])} | "
                     f"{r['throughput_fps']:.2f}장/초 | {num(r['process_peak_rss_mb'])} MB | {num(r['board_ram_max_mb'])} MB | "
                     f"{num(r['temperature_max_c'].get('CPU'), '{:.1f}')} °C | {num(r['power_busy_mw'] and r['power_busy_mw'] / 1000, '{:.2f}')} / "
                     f"{num(r['power_idle_mw'] and r['power_idle_mw'] / 1000, '{:.2f}')} W | {num(r['energy_per_frame_j'], '{:.2f}')} J | "
                     f"{pct(r.get('n1_fpr'))} | {pct(r.get('real_p1_recall'))} | {pct(r.get('generated_unseen_recall'))} |")
    (out / 'nano-pipeline-benchmark.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    for name, r in rows.items():
        if 'pc_parity' in r:
            print(name, 'PC parity', r['pc_parity'])


if __name__ == '__main__':
    main()
