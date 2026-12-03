"""Run the classifier follow-up only after the first controlled result is recorded."""
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch

from camera_glasses.models.stable_region_heads import create_head
from camera_glasses.training.teacher_student import train_condition
from camera_glasses.training.input_regions import now
from camera_glasses.experiments.records import write_json,sha256
from tools.experiments.validate_run import validate


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--runs',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.runs);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        evidence_path=Path(config['first_stage_evidence_file'])
        if sha256(evidence_path)!=config['first_stage_evidence_sha256']:raise ValueError('The first result changed')
        evidence=json.loads(evidence_path.read_text())
        if evidence['next_experiment']!='stable_head' or evidence['primary']['supported']:
            raise ValueError('The first result does not call for this follow-up')
        metadata=json.loads((Path(config['view_cache'])/'metadata.json').read_text())
        if metadata['source_manifest_sha256']!=config['dataset_manifest_sha256']:raise ValueError('Dataset changed')
        audit=json.loads((Path(config['matched_source_cache'])/'metadata.json').read_text())
        saved=torch.load(config['teacher_cache'],map_location='cpu',weights_only=True)
        if saved['identity']['metadata_sha256']!=audit['identity']['metadata_sha256']:raise ValueError('Cached rows changed')
        original=saved['tokens'].cuda();parameters=saved['teacher_parameters'];del saved
        valid=torch.from_numpy(np.load(Path(config['part_cache'])/'valid.npy')).cuda()
        labels=torch.tensor([row['label'] for row in metadata['rows']],device='cuda')
        splits={name:torch.tensor([i for i,row in enumerate(metadata['rows']) if row['split']==name],device='cuda')
                for name in ['train','validation','test']}
        write_json(root/'feature-audit.json',audit)
        for layout in config['layouts']:
            if layout=='anatomical':tokens=original
            else:
                local=torch.from_numpy(np.load(Path(config['matched_source_cache'])/f'{layout}.npy')).cuda()
                tokens=torch.cat([original[:,:1],local],1);del local
            for kind in config['new_head_kinds']:
                for seed in config['seeds']:
                    run=root/f'{layout}__{kind}-s{seed}';run.mkdir();started=time.time()
                    write_json(root/'status.json',dict(state='running',stage=run.name))
                    write_json(run/'status.json',dict(state='running',started_at=now()))
                    settings=dict(config,seed=seed,condition='dinov2_frozen_mil',layout=layout,head_kind=kind,mode='region_head_comparison')
                    try:
                        train_condition(settings,run,dict(valid=valid),labels,splits,metadata,tokens,audit,parameters,
                                        network_factory=lambda:create_head(kind))
                        write_json(run/'status.json',dict(state='completed',finished_at=now(),elapsed_seconds=time.time()-started))
                        write_json(run/'record-validation.json',validate(run))
                    except BaseException:
                        write_json(run/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise
            del tokens;torch.cuda.empty_cache()
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_new_runs=len(config['layouts'])*len(config['new_head_kinds'])*len(config['seeds'])))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
