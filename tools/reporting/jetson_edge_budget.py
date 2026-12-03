"""Summarize the board input rail over each measured inference interval."""
import argparse
import csv
import json
from pathlib import Path


def integrate(samples, start, end):
    if not samples or not samples[0][0] <= start < end <= samples[-1][0]:
        raise ValueError('Power samples must bracket the timing interval')
    energy, peaks = 0., []
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        lo, hi = max(start, t0), min(end, t1)
        if lo >= hi:
            continue
        left = p0 + (p1-p0)*(lo-t0)/(t1-t0)
        right = p0 + (p1-p0)*(hi-t0)/(t1-t0)
        energy += (left+right)/2*(hi-lo)
        peaks.extend((left, right))
    return dict(avg_w=energy/(end-start), peak_sampled_w=max(peaks), energy_j=energy,
                samples_inside=sum(start <= t <= end for t, _ in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    with (args.run_dir/'power.csv').open() as stream:
        samples = [(float(row['monotonic_s']), int(row['POM_5V_IN'])/1000)
                   for row in csv.DictReader(stream)]
    # The runner records eight seconds before it starts any benchmark process.
    idle = integrate(samples, samples[0][0]+1, samples[0][0]+7)
    comparison = {'live_server_baseline': dict(window_s=6, avg_w=idle['avg_w'],
                    scope='Camera web service running without a separate benchmark process')}
    reference_identity = None
    preceding_interval_end = 0.
    for model in ('mobilenet-crop-s44', 'detr-wide-roi-s42', 'dino-max-s42'):
        summary = json.loads((args.run_dir/model/'summary.json').read_text())
        ref = summary['reference_pipeline']
        if summary['state'] != 'completed' or ref['scored'] != 20 or ref['repeats'] != 20:
            raise ValueError('Incomplete classifier execution: '+model)
        identity = (ref['frame_id'], ref['rgb_sha256'], ref['source_sha256'])
        if reference_identity is not None and identity != reference_identity:
            raise ValueError('Reference input differs: '+model)
        reference_identity = identity
        start = ref['reference_start_monotonic_s']
        end = ref['reference_end_monotonic_s']
        if start < preceding_interval_end:
            raise ValueError('Benchmark intervals overlap or are out of order')
        preceding_interval_end = end
        power = integrate(samples, start, end)
        power['joules_per_frame'] = power['energy_j']/ref['repeats']
        comparison[model] = dict(backend=summary['backend'], classifier_ms=summary['model_only_ms'],
            model_bytes=summary['model_file_bytes'], pipeline_ms=ref['pipeline_ms'],
            throughput_fps=ref['throughput_fps'], process_peak_rss_mb=summary['process_peak_rss_mb'],
            board_system=summary['board_system'], power=power, model_sha256=summary['model_sha256'])
    comparison['daepil-yoloe-mobileclip'] = dict(state='blocked', reason='Team archive with exact checkpoint and YOLOE prompt was not available',
        expected_archive='camera-glasses-trained-weights.zip',
        expected_checkpoint_sha256='950a6d5a55987f89bdf66484e12a71dbe7e97e1feced985304be50c35564d0e4')
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
