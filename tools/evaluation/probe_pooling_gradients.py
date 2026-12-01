"""Compare gradient routing with identical trained weights and source validation data."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from camera_glasses.models.part_prototypes import PartMIL
from camera_glasses.models.stable_region_heads import MeanPrototype
from camera_glasses.experiments.records import write_json,sha256
from camera_glasses.evaluation.video import git_state


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text())
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    metadata=json.loads((Path(config['view_cache'])/'metadata.json').read_text())
    saved=torch.load(config['teacher_cache'],map_location='cpu',weights_only=True)
    if saved['identity']['metadata_sha256']!=sha256(Path(config['view_cache'])/'metadata.json'):raise ValueError('Feature rows changed')
    indices=[i for i,row in enumerate(metadata['rows']) if row['split']=='validation']
    tokens=saved['tokens'][indices].cuda();del saved
    valid=torch.from_numpy(np.load(Path(config['part_cache'])/'valid.npy')[indices]).cuda()
    checkpoint=Path(config['baseline_runs'])/'anatomical-s42'/'checkpoint.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    results={}
    for name,head in [('max',PartMIL(384)),('mean',MeanPrototype(384))]:
        head.load_state_dict(state);head=head.cuda().eval().requires_grad_(False)
        counts=[];global_nonzero=0
        for begin in range(0,len(tokens),64):
            values=tokens[begin:begin+64].detach().clone().requires_grad_(True);mask=valid[begin:begin+64]
            logits=head(values,mask)
            gradient=torch.autograd.grad((logits[:,1]-logits[:,0]).sum(),values)[0]
            norm=gradient.norm(dim=-1);threshold=norm.flatten(1).amax(1)[:,None,None]*1e-6
            active=norm>threshold
            counts.extend(active.sum((1,2)).cpu().tolist())
            global_nonzero+=int(active[:,0][mask.sum(1)>0].sum().item())
        values,frequency=np.unique(counts,return_counts=True)
        results[name]=dict(mean_active_feature_tokens=float(np.mean(counts)),
            distribution={str(k):int(v) for k,v in zip(values,frequency)},
            global_gradient_tokens_when_local_is_valid=global_nonzero)
    write_json(output/'result.json',dict(results=results,n_validation_samples=len(indices),
        feature_tokens_per_valid_local_bag=48,same_weights=True,checkpoint_sha256=sha256(checkpoint),
        selected_split='source validation only; no test queries',threshold='1e-6 times the largest per-sample feature-gradient norm',
        quantity='gradient of camera logit minus ordinary logit with respect to frozen patch features',
        actual_pixel_lens_semantics_verified=False,command=sys.argv,**git_state()))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
