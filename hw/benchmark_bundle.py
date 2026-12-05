"""Measure one ONNX bundle per process on the actual Nano; no accuracy claim."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import resource
import time
import os

from hw.nano_runtime import NanoRuntime
from hw.nano_runtime import summarize
from hw.run_detector import board_environment, Tegrastats


def memory():
    rows = Path('/proc/meminfo').read_text().splitlines()
    return {line.split(':')[0]:int(line.split()[1]) for line in rows if line.split(':')[0] in ('MemTotal','MemAvailable','SwapTotal','SwapFree')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--backend', choices=['cpu','trt','hybrid'], default='hybrid')
    parser.add_argument('--runs', type=int, default=50)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--out', required=True)
    parser.add_argument('--reference', help='Private, permitted frame reference JSON; matching PNG must be alongside it')
    parser.add_argument('--reference-runs', type=int, default=20)
    args = parser.parse_args()
    if args.reference_runs < 1:
        parser.error('--reference-runs must be positive')
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    def write(name, data):
        (root/name).write_text(json.dumps(data, indent=2)+'\n')
    write('status.json',dict(state='running',started_at=datetime.now(timezone.utc).isoformat()))
    write('board.json',board_environment())
    write('memory-before.json',memory())
    monitor = Tegrastats(root/'tegrastats.log')
    started = time.monotonic()
    try:
        runtime = NanoRuntime(args.bundle,providers=('cpu',),direct_trt=args.backend=='trt',
                              detector_trt=args.backend in ('hybrid','trt'),target_policy='largest_face')
        write('environment.json',runtime.info)
        loaded = time.monotonic()
        benchmark = runtime.benchmark_model(runs=args.runs,warmup=args.warmup)
        reference_result = None
        if args.reference:
            import hashlib
            import cv2
            reference = Path(args.reference)
            record = json.loads(reference.read_text())
            approved = json.loads(Path('approved_sources.json').read_text())['records']
            if not any(r.get('source_sha256')==record['source_sha256'] and r.get('approved') is True and 'research_evaluation' in r.get('allowed_uses',[]) for r in approved):
                raise ValueError('Reference video permission is not recorded')
            image_path = reference.with_name('reference.png')
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != record['file_sha256']:
                raise ValueError('Reference file changed')
            rgb = cv2.cvtColor(cv2.imread(str(image_path)),cv2.COLOR_BGR2RGB)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != record['rgb_sha256']:
                raise ValueError('Reference RGB changed')
            for _ in range(3):
                runtime.predict(rgb)
            reference_started = time.monotonic()
            rows = [runtime.predict(rgb) for _ in range(args.reference_runs)]
            reference_finished = time.monotonic()
            write('reference-predictions.json',rows)
            reference_result = dict(frame_id=record['frame_id'],rgb_sha256=record['rgb_sha256'],
                source_sha256=record['source_sha256'],pipeline_ms=summarize([r['pipeline_ms'] for r in rows]),
                classifier_ms=summarize([r['inference_ms'] for r in rows if 'inference_ms' in r]),
                scored=sum(r['camera_probability'] is not None for r in rows),repeats=args.reference_runs,
                reference_start_monotonic_s=reference_started,
                reference_end_monotonic_s=reference_finished,
                throughput_fps=args.reference_runs/(reference_finished-reference_started),
                scope='Repeated predecoded frame; includes detector and preprocessing; excludes camera and network; not accuracy')
        system = monitor.stop()
        result = dict(state='completed', bundle=str(Path(args.bundle).resolve()), backend=args.backend,
            source_checkpoint_sha256=runtime.metadata.get('source_checkpoint_sha256'),
            model_sha256=runtime.metadata['model_sha256'], model_only_ms=benchmark,
            model_file_bytes=os.stat(str(Path(args.bundle)/'model.onnx')).st_size,
            model_only_fps=round(1000/benchmark['mean'],3), session_and_detector_load_seconds=round(loaded-started,3),
            total_seconds=round(time.monotonic()-started,3), process_peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
            board_system=system,memory_after=memory(),warmup=args.warmup,runs=args.runs,
            input='fixed-shape synthetic tensors; timing only; not a real accuracy measurement',
            timing_scope='synchronous full classifier graph including output transfer; excludes face detector and camera',
            reference_pipeline=reference_result,
            capture_to_decision='pending separate camera test',stability_30_minutes='pending',
            completed_at=datetime.now(timezone.utc).isoformat())
        write('summary.json',result)
        write('status.json',dict(state='completed'))
        print(json.dumps(result),flush=True)
        runtime.close()
    except Exception as exc:
        monitor.stop()
        write('status.json',dict(state='failed',error=str(exc)))
        raise


if __name__=='__main__':
    main()
