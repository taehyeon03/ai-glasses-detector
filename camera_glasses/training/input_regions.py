"""Compare DINOv2 inputs with a frozen encoder and the same classifier."""
import argparse
import gc
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.training.teacher_student import train_condition
from camera_glasses.experiments.records import sha256, write_json
from tools.experiments.validate_run import validate


def now():
    return datetime.now(timezone.utc).isoformat()


@torch.no_grad()
def full_image_tokens(config, metadata):
    path = Path(config['full_image_cache'])
    source = Path(config['view_cache']) / 'full.npy'
    identity = dict(images_sha256=sha256(source), metadata_sha256=sha256(Path(config['view_cache'])/'metadata.json'),
                    encoder_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),
                    revision=config['teacher_revision'], grid=4, dtype='float32')
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['identity'] != identity:
            raise ValueError('Full-image feature cache does not match the source')
        return saved['tokens'].cuda(), identity
    images = np.load(source, mmap_mode='r')
    encoder = TeacherForInference(config).cuda().eval()
    tokens = torch.empty((len(images), 1, 16, 384), dtype=torch.float32)
    for begin in range(0, len(images), 64):
        end = min(begin+64, len(images))
        values = torch.from_numpy(np.array(images[begin:end], copy=True)).cuda()
        tokens[begin:end, 0] = encoder.encode(values).cpu()
        if begin % 1024 == 0:
            print(f'Full-image features: {end}/{len(images)}', flush=True)
    torch.save(dict(tokens=tokens, identity=identity), path)
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    return tokens.cuda(), identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--runs', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.runs)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/'status.json', dict(state='running', started_at=now(), stage='feature_cache'))
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        metadata = json.loads((Path(config['view_cache'])/'metadata.json').read_text())
        if metadata['source_manifest_sha256'] != config['dataset_manifest_sha256']:
            raise ValueError('Dataset manifest mismatch')
        saved = torch.load(config['teacher_cache'], map_location='cpu', weights_only=True)
        identity = saved['identity']
        if identity['metadata_sha256'] != sha256(Path(config['view_cache'])/'metadata.json'):
            raise ValueError('Teacher feature ordering mismatch')
        if identity['parts_metadata_sha256'] != sha256(Path(config['part_cache'])/'metadata.json'):
            raise ValueError('Part feature ordering mismatch')
        if identity['weights_sha256'] != sha256(Path(config['teacher_dir'])/'model.safetensors'):
            raise ValueError('Encoder checkpoint mismatch')
        teacher_parameters = saved['teacher_parameters']
        parts = saved['tokens'].cuda()
        del saved
        full, full_identity = full_image_tokens(config, metadata)
        labels = torch.tensor([row['label'] for row in metadata['rows']], device='cuda')
        splits = {name: torch.tensor([i for i, row in enumerate(metadata['rows']) if row['split']==name], device='cuda')
                  for name in ['train', 'validation', 'test']}
        valid = torch.from_numpy(np.load(Path(config['part_cache'])/'valid.npy')).cuda()
        for seed in config['seeds']:
            for view in config['input_views']:
                run = root/f'{view}-s{seed}'
                run.mkdir()
                started = time.time()
                write_json(run/'status.json', dict(state='running', started_at=now()))
                tokens = full if view=='full_image' else parts[:, :1] if view=='glasses_crop' else parts
                inputs = dict(valid=valid if view=='local_parts' else valid[:, :0])
                settings = dict(config, seed=seed, condition='dinov2_frozen_mil', input_view=view,
                                mode='dino_input_regions', full_image_feature_identity=full_identity)
                write_json(root/'status.json', dict(state='running', stage=f'{view}-s{seed}'))
                try:
                    train_condition(settings, run, inputs, labels, splits, metadata, tokens,
                                    dict(original_teacher_cache=identity, full_image=full_identity, input_view=view), teacher_parameters)
                    write_json(run/'status.json', dict(state='completed', elapsed_seconds=time.time()-started, finished_at=now()))
                    write_json(run/'record-validation.json', validate(run))
                except BaseException:
                    write_json(run/'status.json', dict(state='failed', traceback=traceback.format_exc(), finished_at=now()))
                    raise
        write_json(root/'status.json', dict(state='completed', finished_at=now(), n_runs=len(config['seeds'])*len(config['input_views'])))
    except BaseException:
        write_json(root/'status.json', dict(state='failed', traceback=traceback.format_exc(), finished_at=now()))
        raise


if __name__=='__main__':
    main()
