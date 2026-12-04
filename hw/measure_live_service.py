"""Measure one model inside the running camera service (camera-glasses.service) on the Jetson Nano.

The benchmark in hw/benchmark_pipeline_frames.py stops the service and feeds stored frames.
This script measures the deployed system instead: the CSI camera, the MJPEG preview and the web page stay on.
It selects the model through POST /model, then polls /status.json and records every new decision:
  - capture_to_decision_ms (camera frame timestamp to the decision) and pipeline_ms
  - the reason of a frame without a score (no glasses, no face), so latency without a face is not mistaken
    for the latency of a full prediction
  - tegrastats every second (RAM, swap, temperatures, CPU and GPU load) with the monotonic time
  - the service process RSS (VmRSS of the service main process) every second
The summary splits the run into windows (default 5 minutes) so that drift of memory, temperature and speed
over 30 minutes is visible. Nothing is judged here: the false-positive rate of live wearing needs a labelled
session and stays pending.
Usage (on the Nano, as jetson-nano):
  python3 -m hw.measure_live_service --model m6-clip-b32 --minutes 30 --out RUN_DIR
"""
import argparse
import json
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAM = re.compile(r'RAM (\d+)/(\d+)MB')
SWAP = re.compile(r'SWAP (\d+)/(\d+)MB')
TEMP = re.compile(r'(\w+)@(-?[\d.]+)C')
GPU = re.compile(r'GR3D_FREQ (\d+)%')
CPU = re.compile(r'CPU \[([^\]]*)\]')


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return dict(count=len(values), p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                mean=float(np.mean(values)), max=float(np.max(values)))


class BoardSampler(threading.Thread):
    """tegrastats lines and the service RSS, each stamped with time.monotonic()."""

    def __init__(self, log_path, pid):
        super().__init__(daemon=True)
        self.log_path, self.pid, self.rows, self.running = log_path, pid, [], True

    def rss_mb(self):
        try:
            for line in Path('/proc/%d/status' % self.pid).read_text().splitlines():
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
        except OSError:
            return None

    def run(self):
        process = subprocess.Popen(['tegrastats', '--interval', '1000'], stdout=subprocess.PIPE, universal_newlines=True)
        with open(str(self.log_path), 'w') as log:
            for line in process.stdout:
                now = time.monotonic()
                log.write('%.3f %s' % (now, line))
                ram, swap, gpu, cpu = RAM.search(line), SWAP.search(line), GPU.search(line), CPU.search(line)
                loads = [int(x.split('%')[0]) for x in cpu.group(1).split(',') if '%' in x] if cpu else []
                self.rows.append(dict(t=now, ram_mb=int(ram.group(1)) if ram else None, swap_mb=int(swap.group(1)) if swap else None,
                                      temps={k: float(v) for k, v in TEMP.findall(line)}, gpu_load=int(gpu.group(1)) if gpu else None,
                                      cpu_load_mean=float(np.mean(loads)) if loads else None, service_rss_mb=self.rss_mb()))
                if not self.running:
                    break
        process.terminate()


def request(url, data=None, timeout=10):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'} if body else {})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        text = response.read().decode()
    return json.loads(text) if text else None


def service_pid():
    out = subprocess.check_output(['systemctl', 'show', '-p', 'MainPID', 'camera-glasses.service'], universal_newlines=True)
    return int(out.strip().split('=')[1])


def window_summary(decisions, board, start, end):
    d = [r for r in decisions if start <= r['t'] < end]
    b = [r for r in board if start <= r['t'] < end]
    scored = [r for r in d if r['score'] is not None]
    temps = {}
    for r in b:
        for k, v in r['temps'].items():
            temps.setdefault(k, []).append(v)
    return dict(start_s=start, end_s=end, decisions=len(d), scored=len(scored),
                decisions_per_s=len(d) / (end - start) if end > start else None,
                capture_to_decision_ms=stats([r['capture_to_decision_ms'] for r in d]),
                capture_to_decision_scored_ms=stats([r['capture_to_decision_ms'] for r in scored]),
                pipeline_scored_ms=stats([r['pipeline_ms'] for r in scored]),
                reasons={k: sum(r['reason'] == k for r in d) for k in sorted({str(r['reason']) for r in d})},
                board_ram_mb_max=max([r['ram_mb'] for r in b if r['ram_mb'] is not None], default=None),
                swap_mb_max=max([r['swap_mb'] for r in b if r['swap_mb'] is not None], default=None),
                service_rss_mb_max=max([r['service_rss_mb'] for r in b if r['service_rss_mb'] is not None], default=None),
                gpu_load_mean=stats([r['gpu_load'] for r in b]) and stats([r['gpu_load'] for r in b])['mean'],
                cpu_load_mean=stats([r['cpu_load_mean'] for r in b]) and stats([r['cpu_load_mean'] for r in b])['mean'],
                temperature_c_max={k: max(v) for k, v in temps.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://100.117.139.13:8765')
    parser.add_argument('--model', required=True, help='key of /models.json, e.g. m6-clip-b32')
    parser.add_argument('--minutes', type=float, default=30)
    parser.add_argument('--window-minutes', type=float, default=5)
    parser.add_argument('--scene', required=True, help='what the camera sees, e.g. "one person, ordinary glasses, desk light"')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    write = lambda name, data: (root / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    started = datetime.now(timezone.utc).isoformat()
    write('status.json', dict(state='running', started_at=started))
    board = None
    try:
        models = {m['key']: m for m in request(args.url + '/models.json')}
        if args.model not in models or models[args.model].get('available') is False:
            raise ValueError('model not offered by the service: %s' % models.get(args.model))
        pid = service_pid()
        board = BoardSampler(root / 'tegrastats.log', pid)
        board.start()
        t_request = time.monotonic()
        request(args.url + '/model', dict(model=args.model))
        while True:  # wait until the new model is loaded
            status = request(args.url + '/status.json')
            if status.get('model') == args.model and status.get('state') not in ('loading_model',):
                break
            if status.get('state') == 'error':
                raise RuntimeError(status.get('error'))
            if time.monotonic() - t_request > 300:
                raise TimeoutError('model did not load in 300 s')
            time.sleep(.5)
        t_loaded = time.monotonic()
        write('environment.json', dict(service_pid=pid, model=args.model, display_name=status.get('display_name'),
                                       engine=status.get('engine'), model_sha256=status.get('model_sha256'),
                                       scene=args.scene, decision_rule=dict(required=status.get('required'), window=status.get('window')),
                                       model_load_seconds=t_loaded - t_request))
        decisions, last_frame, end = [], None, t_loaded + args.minutes * 60
        while time.monotonic() < end:
            status = request(args.url + '/status.json')
            if status.get('model') != args.model:
                raise RuntimeError('the model was changed during the run: %s' % status.get('model'))
            if status.get('frame') != last_frame and status.get('capture_to_decision_ms') is not None:
                last_frame = status.get('frame')
                decisions.append(dict(t=time.monotonic(), frame=last_frame, score=status.get('camera_probability'),
                                      reason=status.get('reason'), state=status.get('state'),
                                      capture_to_decision_ms=status.get('capture_to_decision_ms'),
                                      pipeline_ms=status.get('pipeline_ms'), detector_ms=status.get('detector_ms')))
            time.sleep(.05)
        board.running = False
        board.join(timeout=5)
        step = args.window_minutes * 60
        windows, t = [], t_loaded
        while t < end - 1:
            windows.append(window_summary(decisions, board.rows, t, min(t + step, end)))
            t += step
        write('decisions.json', decisions)
        summary = dict(state='completed', model=args.model, minutes=args.minutes, scene=args.scene,
                       whole_run=window_summary(decisions, board.rows, t_loaded, end), windows=windows,
                       polling='status.json every 0.05 s; a decision that is replaced within 0.05 s is missed',
                       live_false_positive_rate='pending labelled session', started_at=started,
                       completed_at=datetime.now(timezone.utc).isoformat())
        write('summary.json', summary)
        write('status.json', dict(state='completed', started_at=started))
        whole = summary['whole_run']
        print(json.dumps(dict(model=args.model, decisions=whole['decisions'], scored=whole['scored'],
                              capture_to_decision_ms=whole['capture_to_decision_ms'], ram=whole['board_ram_mb_max'],
                              rss=whole['service_rss_mb_max'], temps=whole['temperature_c_max'])), flush=True)
    except Exception as exc:
        if board is not None:
            board.running = False
        write('status.json', dict(state='failed', started_at=started, error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
