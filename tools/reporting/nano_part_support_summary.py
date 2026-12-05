"""Summarize the Nano measurement of the light camera-part detector (L1), alone and as a support.

Input:
  --results DIR   the Nano run folder of experiments/camera_part_localization/run_nano_support_benchmark_20261205.sh
                  (one subfolder per model; NAME and NAME+L1 pair up)
  --part-log CSV  the PC frame log of L1 (set N1), to check that the Nano L1 scores match the PC scores
  --times JSON    times.json of the raw N1 frames; a sorted frame name gives the PC frame index
Output: OUT/nano-part-support.json and .md
The added time is the median of (base+L1) minus the median of the base alone, both from this run.
The 30-minute stability run and the camera-to-decision latency are pending.
"""
import argparse
import csv
import json
from pathlib import Path


def power(results):
    path = Path(results) / 'power.csv'
    if not path.exists():
        return []
    rows = path.read_text().splitlines()[1:]
    return [(float(r.split(',')[0]), int(r.split(',')[1])) for r in rows if r.count(',') >= 1]


def summary(folder, samples):
    status = json.loads((folder / 'status.json').read_text())
    if status.get('state') != 'completed':
        return dict(state=status.get('state'), error=status.get('error'))
    s = json.loads((folder / 'summary.json').read_text())
    w = s['windows_monotonic_s']['run']
    inside = [mw for t, mw in samples if w[0] <= t <= w[1]]
    busy = sum(inside) / len(inside) if inside else None
    return dict(state='completed', frames=s['frames'], scored=s['scored'],
                pipeline_p50_ms=s['pipeline_ms']['p50'], pipeline_p95_ms=s['pipeline_ms']['p95'],
                base_p50_ms=(s.get('base_ms') or {}).get('p50'), part_p50_ms=(s.get('part_ms') or {}).get('p50'),
                throughput_fps=s['throughput_fps'], load_seconds=s['load_seconds'],
                process_peak_rss_mb=s['process_peak_rss_mb'], board_ram_max_mb=s['board']['ram_used_mb_max'],
                swap_max_mb=s['board']['swap_used_mb_max'], temperature_max_c=s['board']['temperature_c_max'],
                power_busy_mw=busy, energy_per_frame_j=None if busy is None else busy / 1000 * (w[1] - w[0]) / s['frames'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', required=True)
    parser.add_argument('--part-log', required=True)
    parser.add_argument('--times', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    samples = power(args.results)
    order = sorted(json.loads(Path(args.times).read_text()))
    pc = {int(r['frame_idx']): (float(r['score']) if r['score'] else None) for r in csv.DictReader(open(args.part_log)) if r['set'] == 'N1'}
    rows = {}
    for folder in sorted(p for p in Path(args.results).iterdir() if p.is_dir()):
        row = summary(folder, samples)
        if row['state'] == 'completed':
            frames = json.loads((folder / 'frames.json').read_text())
            key = 'part_score' if folder.name.endswith('+L1') else ('score' if folder.name.startswith('L1-') else None)
            if key:
                pairs = [(f.get(key), pc.get(order.index(f['frame']))) for f in frames]
                both = [(a, b) for a, b in pairs if a is not None and b is not None]
                row['l1_pc_parity'] = dict(frames=len(both), max_abs_difference=max(abs(a - b) for a, b in both) if both else None,
                                           missing_on_one_side=sum((a is None) != (b is None) for a, b in pairs))
        rows[folder.name] = row
    for name, row in rows.items():
        base = rows.get(name[:-3]) if name.endswith('+L1') else None
        if base and row['state'] == base['state'] == 'completed':
            row['added_p50_ms'] = row['pipeline_p50_ms'] - base['pipeline_p50_ms']
            row['added_p95_ms'] = row['pipeline_p95_ms'] - base['pipeline_p95_ms']
            row['added_peak_rss_mb'] = row['process_peak_rss_mb'] - base['process_peak_rss_mb']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'nano-part-support.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    num = lambda v, f='{:.0f}': '—' if v is None else f.format(v)
    lines = ['# Jetson Nano: L1 단독과 보조 결합의 지연과 메모리', '',
             'N1 허가 프레임 100장. 서비스 정지. DVFS. ONNX Runtime CPU 4 스레드. 30분 안정성과 카메라부터 결과까지의 지연은 pending.', '',
             '| 파이프라인 | p50 ms | p95 ms | 추가 p50 ms | FPS | 프로세스 최대 RSS MB | 추가 RSS MB | 보드 RAM 최대 MB | 평균 전력 W | L1 PC 일치 (최대 차이) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for name, r in rows.items():
        if r['state'] != 'completed':
            lines.append(f"| {name} | 실패: {r.get('error')} |||||||||")
            continue
        parity = r.get('l1_pc_parity')
        lines.append(f"| {name} | {num(r['pipeline_p50_ms'])} | {num(r['pipeline_p95_ms'])} | {num(r.get('added_p50_ms'))} | "
                     f"{num(r['throughput_fps'], '{:.1f}')} | {num(r['process_peak_rss_mb'])} | {num(r.get('added_peak_rss_mb'))} | "
                     f"{num(r['board_ram_max_mb'])} | {num(None if r['power_busy_mw'] is None else r['power_busy_mw'] / 1000, '{:.1f}')} | "
                     f"{'—' if not parity else '{} 프레임, {:.1e}'.format(parity['frames'], parity['max_abs_difference'] or 0)} |")
    (out / 'nano-part-support.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
