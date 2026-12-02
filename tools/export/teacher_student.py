"""Export each validated pilot checkpoint. Keep failed exports for diagnosis."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

from camera_glasses.experiments.records import sha256,write_json
from tools.experiments.validate_run import validate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--runs',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text());root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    failed=[]
    for condition in config['conditions']:
        run=Path(args.runs)/f'{condition}-s{config["seed"]}'
        target=root/f'pilot-{condition}-s{config["seed"]}'
        write_json(root/'phase-status.json',dict(state='waiting_for_training',condition=condition))
        while True:
            if (run/'status.json').exists():
                state=json.loads((run/'status.json').read_text())['state']
                if state=='completed':break
                if state=='failed':raise RuntimeError(f'Training failed: {condition}')
            parent=Path(args.runs)/'phase-status.json'
            if parent.exists() and json.loads(parent.read_text())['state']=='failed':
                raise RuntimeError('Parent study failed')
            time.sleep(5)
        validate(run)
        if target.exists():
            parity=json.loads((target/'parity.json').read_text())
            manifest=json.loads((target/'manifest.json').read_text())
            if not parity['passed'] or sha256(target/'model.onnx')!=manifest['model_sha256']:
                raise ValueError('Existing export is invalid')
            continue
        write_json(root/'phase-status.json',dict(state='exporting',condition=condition))
        result=subprocess.run([sys.executable,'-u','-m','tools.export.global_local',
            '--run',str(run),'--output',str(target)])
        if result.returncode:
            failed.append(condition)
    write_json(root/'phase-status.json',dict(state='completed' if not failed else 'completed_with_failures',
        failed=failed,finished_at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
