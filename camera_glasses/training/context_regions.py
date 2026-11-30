"""Train fixed context policies on the same immutable cached DINOv2 features."""
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from camera_glasses.models.context_regions import ContextMeanLinear, layout_for
from camera_glasses.training.teacher_student import train_condition
from camera_glasses.training.input_regions import now
from camera_glasses.training.region_controls import identity
from camera_glasses.experiments.records import sha256,write_json
from tools.experiments.validate_run import validate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--runs',required=True)
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    root=Path(args.runs);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        if 'previous_evidence_file' in config:
            if sha256(config['previous_evidence_file'])!=config['previous_evidence_sha256']:
                raise ValueError('The recorded first result changed')
        metadata=json.loads((Path(config['view_cache'])/'metadata.json').read_text())
        if metadata['source_manifest_sha256']!=config['dataset_manifest_sha256']:
            raise ValueError('Dataset changed')
        audit=json.loads((Path(config['matched_source_cache'])/'metadata.json').read_text())
        if audit['identity']!=identity(config):raise ValueError('Feature source changed')
        saved=torch.load(config['teacher_cache'],map_location='cpu',weights_only=True)
        if saved['identity']['metadata_sha256']!=audit['identity']['metadata_sha256']:
            raise ValueError('Teacher rows changed')
        if saved['identity']['weights_sha256']!=audit['identity']['encoder_sha256']:
            raise ValueError('Encoder changed')
        original=saved['tokens'].cuda();parameters=saved['teacher_parameters'];del saved
        valid=torch.from_numpy(np.load(Path(config['part_cache'])/'valid.npy')).cuda()
        labels=torch.tensor([r['label'] for r in metadata['rows']],device='cuda')
        splits={name:torch.tensor([i for i,r in enumerate(metadata['rows']) if r['split']==name],device='cuda')
                for name in ['train','validation','test']}
        write_json(root/'feature-audit.json',audit)
        for policy in config['new_policies']:
            layout=layout_for(policy)
            if layout=='anatomical':tokens=original
            else:
                path=Path(config['matched_source_cache'])/f'{layout}.npy'
                if sha256(path)!=audit['feature_sha256'][layout]:raise ValueError('Feature values changed')
                local=torch.from_numpy(np.load(path)).cuda()
                tokens=torch.cat([original[:,:1],local],1);del local
            for seed in config['seeds']:
                run=root/f'{policy}-s{seed}';run.mkdir();started=time.time()
                write_json(root/'status.json',dict(state='running',stage=run.name))
                write_json(run/'status.json',dict(state='running',started_at=now()))
                settings=dict(config,seed=seed,condition='dinov2_frozen_mil',policy=policy,
                              layout=layout,mode='coverage_preserving_inputs')
                try:
                    train_condition(settings,run,dict(valid=valid),labels,splits,metadata,tokens,audit,parameters,
                                    network_factory=lambda:ContextMeanLinear(policy))
                    write_json(run/'status.json',dict(state='completed',finished_at=now(),elapsed_seconds=time.time()-started))
                    write_json(run/'record-validation.json',validate(run))
                except BaseException:
                    write_json(run/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise
            del tokens;torch.cuda.empty_cache()
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_new_runs=len(config['new_policies'])*len(config['seeds'])))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
