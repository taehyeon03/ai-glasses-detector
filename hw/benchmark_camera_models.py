"""Measure complete score paths on a verified reference frame without saving it."""
import argparse
import json
from pathlib import Path
import time

import cv2

from hw.daepil_runtime import DaepilRuntime
from hw.nano_runtime import NanoRuntime, sha256, summarize
from hw.run_detector import Tegrastats, board_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    record = json.loads(args.reference.read_text())
    approval = Path('approved_sources.json')
    if not approval.exists():
        approval = Path('data_manifests/video/approved_sources_20261202.json')
    records = json.loads(approval.read_text())['records']
    if not any(row.get('source_sha256') == record['source_sha256'] and row.get('approved') is True
               and 'research_evaluation' in row.get('allowed_uses',[]) for row in records):
        raise ValueError('Reference has no permission record')
    image = args.reference.with_name('reference.png')
    if sha256(image) != record['file_sha256']:
        raise ValueError('Reference file hash mismatch')
    rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
    import hashlib
    if hashlib.sha256(rgb.tobytes()).hexdigest() != record['rgb_sha256']:
        raise ValueError('Reference RGB hash mismatch')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'board.json').write_text(json.dumps(board_environment(),indent=2))
    for name in ('nano-daepil-test','nano-parts-gate-s44'):
        monitor = Tegrastats(args.out/(name+'.txt'))
        try:
            if name == 'nano-daepil-test':
                runtime = DaepilRuntime(Path('..')/name)
            else:
                runtime = NanoRuntime(Path('..')/name,providers=('cpu',),detector_trt=True,
                                      target_policy='largest_face')
            for _ in range(3):
                runtime.predict(rgb)
            start = time.monotonic()
            rows = [runtime.predict(rgb) for _ in range(20)]
            seconds = time.monotonic()-start
            result = dict(model=name,environment=runtime.info,
                          pipeline_ms=summarize([x['pipeline_ms'] for x in rows]),
                          throughput_fps=20/seconds,reference_frame_sha256=record['rgb_sha256'],
                          scored=sum(x['camera_probability'] is not None for x in rows),
                          scope='Reference image replay with MobileNet live server running')
            runtime.close()
            del runtime
        finally:
            system = monitor.stop()
        result['system'] = system
        (args.out/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
