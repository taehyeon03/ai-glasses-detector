"""Measure one full model pipeline on the Jetson Nano with real permitted frames.

One process runs one model, so that memory peaks belong to that model.
Each frame goes through the same path as the live camera: glasses or face detection, crop and classification.
The script records:
  - pipeline, detector and classifier time per frame (p50, p95, mean) and the throughput
  - the board RAM and swap and the temperatures from tegrastats every second
  - the process peak RSS
  - the board input power (INA3221 POM_5V_IN) every 0.1 s, and the energy per frame
    (the rails need root; when they are not readable, the run records the monotonic windows so that a
    root sampler's power.csv can be matched afterwards by tools/reporting/nano_pipeline_benchmark.py)
  - the score of every frame, so that the Nano scores can be compared with the PC frame logs
With --part-bundle, the light camera-part detector (hw/camera_part_support.py) runs after the base model
on every frame; the frame rows then also hold part_score, base_ms and part_ms. --runtime camera-part runs
that detector alone with --bundle.
Frames must be listed in --frame-list with their sha256; a changed or unlisted frame stops the run.
The camera, the network and the browser display are not part of this timing.
"""
import argparse
import glob
import hashlib
import json
import os
import resource
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from hw.run_detector import Tegrastats, board_environment


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return dict(count=len(values), p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                mean=float(np.mean(values)), max=float(np.max(values)))


class PowerSampler(threading.Thread):
    """Read the INA3221 rails every 0.1 s with the shared monotonic clock."""

    def __init__(self, path):
        super().__init__(daemon=True)
        matches = glob.glob('/sys/bus/i2c/devices/6-0040/iio:device*')
        self.device = Path(matches[0]) if matches else None
        self.path, self.rows, self.running, self.error = path, [], True, None

    def run(self):
        if self.device is None:
            self.error = 'INA3221 not found'
            return
        try:
            self.sample()
        except OSError as exc:  # the rails are readable by root only on JetPack 4.6
            self.error = repr(exc)

    def sample(self):
        names = [(self.device / ('rail_name_%d' % i)).read_text().strip() for i in range(3)]
        with open(str(self.path), 'w') as stream:
            stream.write(','.join(['monotonic_s'] + names) + '\n')
            while self.running:
                values = [int((self.device / ('in_power%d_input' % i)).read_text()) for i in range(3)]
                now = time.monotonic()
                self.rows.append((now, values[0]))
                stream.write(','.join(map(str, [now] + values)) + '\n')
                time.sleep(.1)

    def window(self, start, end):
        inside = [mw for t, mw in self.rows if start <= t <= end]
        return dict(samples=len(inside), mean_mw=float(np.mean(inside)) if inside else None,
                    max_mw=max(inside) if inside else None)


def make_runtime(kind, bundle, yoloe, calibration, threads):
    if kind == 'camera-part':
        from hw.camera_part_support import CameraPartRuntime
        return CameraPartRuntime(bundle, threads=threads)
    if kind == 'clip-crop':
        from hw.comparison_onnx_runtimes import ClipCropRuntime
        return ClipCropRuntime(bundle, threads=threads)
    if kind == 'single-stage-yolo':
        from hw.comparison_onnx_runtimes import SingleStageYoloRuntime
        return SingleStageYoloRuntime(bundle, threads=threads)
    if kind == 'daepil':
        from hw.daepil_runtime import DaepilRuntime
        return DaepilRuntime(bundle, threads=threads)
    if kind == 'yoloe-crop':
        from hw.yoloe_glasses_crop import YoloeCropRuntime
        return YoloeCropRuntime(bundle, yoloe, calibration, yoloe_threads=threads, ort_threads=threads, providers=('cpu',), target_policy='largest_face')
    from hw.nano_runtime import NanoRuntime
    return NanoRuntime(bundle, ort_threads=threads, providers=('cpu',), target_policy='largest_face')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, help='plan ID and name, e.g. M6-yoloe-clip-b32')
    parser.add_argument('--runtime', choices=['camera-part', 'clip-crop', 'single-stage-yolo', 'daepil', 'yoloe-crop', 'nano'], required=True)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--yoloe')
    parser.add_argument('--calibration')
    parser.add_argument('--frames', required=True, help='folder of permitted PNG frames')
    parser.add_argument('--frame-list', required=True, help='JSON {filename: sha256} of the frames to use')
    parser.add_argument('--part-bundle', help='L1 camera-part bundle; it runs after the base model as a support')
    parser.add_argument('--threads', type=int, default=4, help='ONNX Runtime intra-op threads for every session of the pipeline')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--idle-seconds', type=float, default=5)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    write = lambda name, data: (root / name).write_text(json.dumps(data, indent=2) + '\n')
    write('status.json', dict(state='running', started_at=datetime.now(timezone.utc).isoformat()))
    write('board.json', board_environment())
    power = PowerSampler(root / 'power.csv')
    power.start()
    monitor = Tegrastats(root / 'tegrastats.log')
    try:
        listing = json.loads(Path(args.frame_list).read_text())
        frames = []
        for name in sorted(listing):
            data = Path(args.frames, name).read_bytes()
            if hashlib.sha256(data).hexdigest() != listing[name]:
                raise ValueError('frame changed or not permitted: ' + name)
            frames.append((name, cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)))
        idle_start = time.monotonic()
        time.sleep(args.idle_seconds)
        idle_end = time.monotonic()
        load_start = time.monotonic()
        runtime = make_runtime(args.runtime, args.bundle, args.yoloe, args.calibration, args.threads)
        if args.part_bundle:
            from hw.camera_part_support import CameraPartRuntime, PartSupportRuntime
            runtime = PartSupportRuntime(runtime, CameraPartRuntime(args.part_bundle, threads=args.threads))
        load_end = time.monotonic()
        write('environment.json', getattr(runtime, 'info', {}))
        for _, rgb in frames[:args.warmup]:
            runtime.predict(rgb)
        rows = []
        run_start = time.monotonic()
        for name, rgb in frames:
            result = runtime.predict(rgb)
            rows.append(dict(frame=name, score=result.get('camera_probability'), reason=result.get('reason'),
                             pipeline_ms=result.get('pipeline_ms'), detector_ms=result.get('detector_ms'),
                             classifier_ms=result.get('inference_ms'),
                             **{k: result[k] for k in ('part_score', 'part_reason', 'base_ms', 'part_ms') if k in result}))
        run_end = time.monotonic()
        board = monitor.stop()
        power.running = False
        power.join(timeout=2)
        busy, idle = power.window(run_start, run_end), power.window(idle_start, idle_end)
        seconds = run_end - run_start
        summary = dict(state='completed', model=args.model, runtime=args.runtime, onnx_threads=args.threads, bundle=str(Path(args.bundle).resolve()),
                       frames=len(rows), warmup=args.warmup, scored=sum(r['score'] is not None for r in rows),
                       pipeline_ms=stats([r['pipeline_ms'] for r in rows]), detector_ms=stats([r['detector_ms'] for r in rows]),
                       classifier_ms=stats([r['classifier_ms'] for r in rows]),
                       part_bundle=args.part_bundle and str(Path(args.part_bundle).resolve()),
                       base_ms=stats([r.get('base_ms') for r in rows]), part_ms=stats([r.get('part_ms') for r in rows]),
                       throughput_fps=len(rows) / seconds, load_seconds=load_end - load_start,
                       process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                       board=board, power_idle=idle, power_busy=busy, power_error=power.error,
                       windows_monotonic_s=dict(idle=[idle_start, idle_end], load=[load_start, load_end], run=[run_start, run_end]),
                       energy_per_frame_j=None if busy['mean_mw'] is None else busy['mean_mw'] / 1000 * seconds / len(rows),
                       timing_scope='predecoded frames; detector, crop, preprocessing and classifier; excludes camera, network and display',
                       capture_to_decision='pending separate camera test', stability_30_minutes='pending',
                       completed_at=datetime.now(timezone.utc).isoformat())
        write('frames.json', rows)
        write('summary.json', summary)
        write('status.json', dict(state='completed'))
        print(json.dumps({k: summary[k] for k in ('model', 'pipeline_ms', 'throughput_fps', 'process_peak_rss_mb')}), flush=True)
        runtime.close()
    except Exception as exc:
        monitor.stop()
        power.running = False
        write('status.json', dict(state='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
