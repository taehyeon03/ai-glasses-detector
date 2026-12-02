"""Train matched-budget region controls using frozen source features."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from camera_glasses.data.matched_regions import crop_layouts, LAYOUTS
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.training.teacher_student import train_condition
from camera_glasses.training.input_regions import now
from camera_glasses.experiments.records import sha256,write_json
from tools.experiments.validate_run import validate


def identity(config):
    return dict(metadata_sha256=sha256(Path(config['view_cache'])/'metadata.json'),
                parts_metadata_sha256=sha256(Path(config['part_cache'])/'metadata.json'),
                encoder_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),
                crop_code_sha256=sha256(Path(__file__).resolve().parents[1]/'data/matched_regions.py'),
                layouts=LAYOUTS,input_sizes=[112,112],grid=4,dtype='float32')


@torch.no_grad()
def build_features(config,metadata):
    root=Path(config['matched_source_cache']);ident=identity(config)
    if (root/'metadata.json').exists():
        saved=json.loads((root/'metadata.json').read_text())
        if saved['identity']!=ident:raise ValueError('Source feature identity changed')
        return saved
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        count=len(metadata['rows'])
        arrays={name:np.lib.format.open_memmap(root/f'{name}.npy',mode='w+',dtype=np.float32,shape=(count,3,16,384))
                for name in LAYOUTS if name!='anatomical'}
        old_parts=np.load(Path(config['part_cache'])/'parts.npy',mmap_mode='r')
        encoder=TeacherForInference(config).cuda().eval()
        fallbacks=Counter();checked=0
        def prepare(index):
            row=metadata['rows'][index]
            with Image.open(row['path']) as source:
                image=source.convert('RGB')
                transform=dict(left=0,top=0,scale_x=224/image.width,scale_y=224/image.height,width=image.width,height=image.height)
                layouts,valid,audit,boxes=crop_layouts(image,row['geometry'],transform,row['sample_id'])
            if not np.array_equal(layouts['anatomical'],old_parts[index]):
                raise ValueError(f'The reference pixels changed: {row["sample_id"]}')
            return layouts,audit
        with ThreadPoolExecutor(max_workers=6) as workers:
            for begin in range(0,count,32):
                indices=list(range(begin,min(begin+32,count)))
                batch=list(workers.map(prepare,indices))
                checked+=len(batch)
                for _,audit in batch:fallbacks.update(audit['fallbacks'])
                values=np.stack([[item[0][name] for name in arrays] for item in batch])
                images=torch.from_numpy(values.reshape(-1,3,112,112)).cuda()
                encoded=encoder.encode(images).reshape(len(batch),len(arrays),3,16,384).cpu().numpy()
                for column,name in enumerate(arrays):arrays[name][indices]=encoded[:,column]
                if begin%512==0:print(f'Matched source features {begin+len(batch)}/{count}',flush=True)
        for array in arrays.values():array.flush()
        saved=dict(identity=ident,n=count,reference_pixel_checks_passed=checked,fallbacks=dict(fallbacks),
                   reference_valid_sha256=sha256(Path(config['part_cache'])/'valid.npy'),
                   feature_sha256={name:sha256(root/f'{name}.npy') for name in arrays})
        write_json(root/'metadata.json',saved)
        write_json(root/'status.json',dict(state='completed',finished_at=now()))
        del encoder;torch.cuda.empty_cache()
        return saved
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--runs',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.runs)
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    write_json(root/'status.json',dict(state='running',stage='source_features',started_at=now()))
    try:
        metadata=json.loads((Path(config['view_cache'])/'metadata.json').read_text())
        if metadata['source_manifest_sha256']!=config['dataset_manifest_sha256']:raise ValueError('Dataset changed')
        audit=build_features(config,metadata);write_json(root/'feature-audit.json',audit)
        saved=torch.load(config['teacher_cache'],map_location='cpu',weights_only=True)
        if saved['identity']['metadata_sha256']!=audit['identity']['metadata_sha256']:raise ValueError('Teacher rows changed')
        if saved['identity']['weights_sha256']!=audit['identity']['encoder_sha256']:raise ValueError('Teacher weights changed')
        original=saved['tokens'].cuda();parameters=saved['teacher_parameters'];del saved
        valid=torch.from_numpy(np.load(Path(config['part_cache'])/'valid.npy')).cuda()
        labels=torch.tensor([row['label'] for row in metadata['rows']],device='cuda')
        splits={name:torch.tensor([i for i,row in enumerate(metadata['rows']) if row['split']==name],device='cuda')
                for name in ['train','validation','test']}
        for layout in config['layouts']:
            if layout=='anatomical':tokens=original
            else:
                local=torch.from_numpy(np.array(np.load(Path(config['matched_source_cache'])/f'{layout}.npy'),copy=True)).cuda()
                tokens=torch.cat([original[:,:1],local],dim=1);del local
            for seed in config['seeds']:
                run=root/f'{layout}-s{seed}';run.mkdir();started=time.time()
                write_json(root/'status.json',dict(state='running',stage=run.name))
                write_json(run/'status.json',dict(state='running',started_at=now()))
                settings=dict(config,seed=seed,condition='dinov2_frozen_mil',layout=layout,mode='matched_region_control')
                try:
                    train_condition(settings,run,dict(valid=valid),labels,splits,metadata,tokens,audit,parameters)
                    write_json(run/'status.json',dict(state='completed',finished_at=now(),elapsed_seconds=time.time()-started))
                    write_json(run/'record-validation.json',validate(run))
                except BaseException:
                    write_json(run/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise
            del tokens;torch.cuda.empty_cache()
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_runs=len(config['layouts'])*len(config['seeds'])))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
