"""Map source-level removal sensitivity without retraining classifiers."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from camera_glasses.data.aspect_ratio import letterbox, original_box
from camera_glasses.data.image_transforms import PARTS, add_bridge_region
from camera_glasses.evaluation.lens_interventions import intervene
from camera_glasses.evaluation.region_scan import grid_boxes
from camera_glasses.evaluation.video import git_state
from camera_glasses.experiments.records import sha256, write_json
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.stable_region_heads import create_head
from camera_glasses.training.input_regions import now
from tools.evaluation.lens_evidence import prepare, encode


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/'status.json', dict(state='running', started_at=now()))
    try:
        torch.set_num_threads(4); cv2.setNumThreads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        manifest = json.loads(Path(config['scan_manifest']).read_text())
        from camera_glasses.data.source_permissions import assert_picture_manifest
        assert_picture_manifest(manifest)
        review = Path(config['review_root'])
        if sha256(review/'metadata.json') != manifest['metadata_sha256']:
            raise ValueError('Source metadata changed')
        if sha256(config['view_review']) != manifest['view_review_sha256']:
            raise ValueError('Pose snapshot changed')
        metadata = {m['sample_id']:m for m in json.loads((review/'metadata.json').read_text())['rows']}
        teacher = TeacherForInference(config).cuda().eval().requires_grad_(False)
        heads, hashes = {}, {}
        for kind in config['models']:
            for seed in config['seeds']:
                folder = Path(config['baseline_runs'])/f'anatomical-s{seed}' if kind == 'max_prototype' else Path(config['follow_runs'])/f'anatomical__mean_linear-s{seed}'
                checkpoint = folder/'checkpoint.pt'
                head = create_head(kind).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
                heads[kind,seed] = head
                hashes[f'{kind}-s{seed}'] = sha256(checkpoint)
        write_json(root/'config.json', config)
        write_json(root/'source-manifest.json', manifest)
        write_json(root/'provenance.json', dict(config=config,config_sha256=sha256(args.config),
            manifest_sha256=sha256(config['scan_manifest']), command=sys.argv,started_at=now(),
            python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,
            device=torch.cuda.get_device_name(),head_sha256=hashes,
            encoder_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),**git_state()))
        designs, skipped = [], []
        with (root/'predictions.jsonl').open('x') as output:
            for record in manifest['records']:
                sid = record['sample_id']; meta = metadata[sid]
                if meta['geometry'] is None:
                    skipped.append(dict(sample_id=sid,reason='source_geometry_missing'))
                    write_json(root/'skipped.json',dict(records=skipped))
                    continue
                rgb = np.asarray(Image.open(meta['path']).convert('RGB'))
                if hashlib.sha256(rgb.tobytes()).hexdigest() != record['rgb_sha256']:
                    raise ValueError('Source pixels changed')
                _, transform = letterbox(Image.fromarray(rgb),224)
                geometry = meta['geometry']
                baseline, valid = prepare(rgb,geometry,transform)
                crops = [original_box(add_bridge_region(geometry,224)['regions'][name],transform) for name in PARTS]
                specs = [dict(name='original'),dict(name='identity')]
                inputs = [baseline,baseline.copy()]
                changed = [0,0]
                for scale, fraction in enumerate(config['patch_fractions']):
                    for patch in grid_boxes(crops,rgb.shape,config['grid_points'],fraction):
                        for operator in config['operators']:
                            spec = dict(patch,scale=scale,operator=operator,name='grid')
                            altered = intervene(rgb,[patch['box']],operator,f'{sid}:{scale}:{patch["region"]}:{patch["ix"]}:{patch["iy"]}:{operator}')
                            parts,new_valid = prepare(altered,geometry,transform)
                            if not np.array_equal(valid,new_valid):
                                raise ValueError('Geometry changed')
                            inputs.append(parts); specs.append(spec)
                            changed.append(int(np.count_nonzero(parts != baseline)))
                tokens = encode(teacher,inputs,config['encoder_batch_size'])
                valid_t = torch.from_numpy(valid).cuda().expand(len(inputs),-1)
                for (kind,seed),head in heads.items():
                    logits = head(tokens,valid_t)
                    if not torch.isfinite(logits).all() or (logits[0]-logits[1]).abs().max() > 1e-6:
                        raise ValueError('Nonfinite or inconsistent identity prediction')
                    probs = logits.softmax(1)[:,1].cpu().numpy()
                    margins = (logits[:,1]-logits[:,0]).cpu().numpy()
                    sign = 1 if record['label'] == 1 else -1
                    for i,spec in enumerate(specs):
                        row = dict(record,kind=kind,seed=seed,**spec,
                            probability=float(probs[i]),margin=float(margins[i]),
                            correct_probability_drop=float(sign*(probs[0]-probs[i])),
                            correct_margin_drop=float(sign*(margins[0]-margins[i])),
                            changed_local_channel_values=changed[i])
                        output.write(json.dumps(row)+'\n')
                output.flush()
                designs.append(dict(record,crops=crops,shape=list(rgb.shape),active_local_views=valid.tolist(),specs=specs))
                write_json(root/'design.json',dict(records=designs))
                print(f'Completed {len(designs)}/{len(manifest["records"])}: {sid}',flush=True)
        write_json(root/'skipped.json',dict(records=skipped))
        write_json(root/'status.json',dict(state='completed',finished_at=now(),analyzed=len(designs),skipped=len(skipped),training_performed=False,independent_final_test=False,nano_validation='pending'))
    except BaseException as error:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),error_type=type(error).__name__,error=str(error)))
        raise


if __name__ == '__main__':
    main()
