"""Optional adapter for this repository's ONNX bundles; own models can write JSONL."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from camera_glasses.inference.onnx import Runtime
from camera_glasses.experiments.records import write_json,sha256
from camera_glasses.evaluation.video import git_state


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);parser.add_argument('--bundle',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--geometry-policy',choices=['stretch','letterbox'],default='letterbox')
    args=parser.parse_args();source=Path(args.dataset);data=json.loads(source.read_text())
    from camera_glasses.data.source_permissions import assert_dataset
    assert_dataset(data)
    runtime=Runtime(args.bundle,geometry_policy=args.geometry_policy)
    output=Path(args.output);metadata=output.with_suffix('.metadata.json')
    if output.exists() or metadata.exists():raise FileExistsError('Use a new prediction output path')
    provenance=dict(state='running',dataset_sha256=sha256(source),model_sha256=runtime.metadata['model_sha256'],
                    bundle_name=Path(args.bundle).name,geometry_policy=args.geometry_policy,**git_state())
    write_json(metadata,provenance)
    with output.open('x') as stream:
        for row in data['frames']:
            with Image.open(source.parent/row['path']) as image:rgb=np.asarray(image.convert('RGB'))
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=row['rgb_sha256']:raise ValueError('Input RGB changed')
            start=time.perf_counter();prediction=runtime.predict(rgb)
            stream.write(json.dumps(dict(frame_id=row['frame_id'],rgb_sha256=row['rgb_sha256'],camera_score=prediction['camera_probability'],
                reason=prediction['reason'],inference_ms=(time.perf_counter()-start)*1000,model_sha256=runtime.metadata['model_sha256']))+'\n')

    write_json(metadata,dict(provenance,state='completed',n_frames=len(data['frames'])))


if __name__=='__main__':main()
