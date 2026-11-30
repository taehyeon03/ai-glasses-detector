"""Score matched crop layouts from one immutable video cache."""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from camera_glasses.data.matched_regions import LAYOUTS
from camera_glasses.evaluation.video import summarize_segment,parse_time,git_state
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.models.part_prototypes import PartMIL
from camera_glasses.models.stable_region_heads import create_head
from camera_glasses.training.input_regions import now
from tools.evaluation.compare_video_models import report
from tools.evaluation.video_dataset import load_set


def macro_f1(cm):
    denominator=cm.sum(-1)+cm.sum(-2)
    return (2*np.diagonal(cm,axis1=-2,axis2=-1)/np.maximum(denominator,1e-12)).mean(-1)


def controlled_evidence(models,seeds,repeats=2000,minimum_effect=.03,required_positive_seeds=4):
    names=[f'{layout}-s{seed}' for layout in LAYOUTS for seed in seeds]
    lookup={name:{(s['case_id'],s['index']):s for s in models[name]['segments']
                  if s['label'] in {'ordinary_glasses','camera_glasses'} and s['prediction'] is not None} for name in names}
    common=set.intersection(*(set(items) for items in lookup.values()))
    if not common:raise ValueError('No common binary decisions')
    cases=sorted({key[0] for key in common});positions={key:i for i,key in enumerate(cases)}
    matrices=np.zeros((len(names),len(cases),2,2),np.int64)
    for column,name in enumerate(names):
        for key in common:
            row=lookup[name][key]
            matrices[column,positions[key[0]],int(row['label']=='camera_glasses'),int(row['prediction']=='camera_glasses')]+=1
    observed=macro_f1(matrices.sum(1)).reshape(len(LAYOUTS),len(seeds))
    rng=np.random.default_rng(20261130)
    counts=rng.multinomial(len(cases),np.full(len(cases),1/len(cases)),size=repeats)
    samples=macro_f1(np.einsum('rv,mvij->rmij',counts,matrices)).reshape(repeats,len(LAYOUTS),len(seeds))
    fixed=samples[:,0].mean(-1)-samples[:,2:].mean((1,2))
    seed_draws=rng.integers(0,len(seeds),(repeats,len(seeds)))
    paired=np.take_along_axis(samples,np.broadcast_to(seed_draws[:,None,:],samples.shape),axis=2).mean(2)
    crossed=paired[:,0]-paired[:,2:].mean(1)
    per_seed=observed[0]-observed[2:].mean(0)
    difference=float(per_seed.mean());fixed_ci=np.quantile(fixed,[.025,.975]).tolist();crossed_ci=np.quantile(crossed,[.025,.975]).tolist()
    supported=bool(difference>=minimum_effect and fixed_ci[0]>0 and crossed_ci[0]>0 and np.count_nonzero(per_seed>0)>=required_positive_seeds)
    return dict(conditions={layout:dict(mean=float(observed[i].mean()),std=float(observed[i].std(ddof=1)),
                    by_seed={str(seed):float(value) for seed,value in zip(seeds,observed[i])}) for i,layout in enumerate(LAYOUTS)},
        primary=dict(contrast='anatomical minus the mean of three matched random layouts',mean_difference=difference,
            video_bootstrap_interval95=fixed_ci,video_and_seed_bootstrap_interval95=crossed_ci,
            by_seed_difference=per_seed.tolist(),n_positive_seeds=int(np.count_nonzero(per_seed>0)),
            minimum_effect=minimum_effect,required_positive_seeds=required_positive_seeds,supported=supported),
        n_videos=len(cases),n_common_binary_segments=len(common),bootstrap_repeats=repeats,
        next_experiment='cross_seed_occlusion' if supported else 'stable_head',
        actual_lens_claim='not evaluated; independent confirmed aperture annotations required')


def head_evidence(models,config):
    from tools.reporting.input_regions import common_segments
    seeds=config['seeds'];kinds=['max_prototype']+config['new_head_kinds']
    names=[f'{layout}__{kind}-s{seed}' for layout in config['layouts'] for kind in kinds for seed in seeds]
    matched=common_segments(models,names)
    cases=sorted({s['case_id'] for s in matched[names[0]]});positions={case:i for i,case in enumerate(cases)}
    matrices=np.zeros((len(names),len(cases),2,2),np.int64)
    for m,name in enumerate(names):
        for row in matched[name]:
            matrices[m,positions[row['case_id']],int(row['label']=='camera_glasses'),int(row['prediction']=='camera_glasses')]+=1
    observed=macro_f1(matrices.sum(1)).reshape(len(config['layouts']),len(kinds),len(seeds))
    rng=np.random.default_rng(20261130);repeats=config['bootstrap_repeats']
    counts=rng.multinomial(len(cases),np.full(len(cases),1/len(cases)),size=repeats)
    boot=macro_f1(np.einsum('rv,mvij->rmij',counts,matrices)).reshape(repeats,len(config['layouts']),len(kinds),len(seeds))
    draws=rng.integers(0,len(seeds),(repeats,len(seeds)))
    crossed=np.take_along_axis(boot,np.broadcast_to(draws[:,None,None,:],boot.shape),axis=3).mean(3)
    result=dict(conditions={},contrasts={},n_videos=len(cases),n_common_binary_segments=len(matched[names[0]]),
                actual_lens_claim='not evaluated; confirmed aperture locations still required',
                first_stage_evidence_sha256=config['first_stage_evidence_sha256'])
    for i,layout in enumerate(config['layouts']):
        result['conditions'][layout]={};result['contrasts'][layout]={}
        for k,kind in enumerate(kinds):
            values=observed[i,k]
            result['conditions'][layout][kind]=dict(mean=float(values.mean()),std=float(values.std(ddof=1)),
                by_seed={str(seed):float(value) for seed,value in zip(seeds,values)})
            if k:
                delta=crossed[:,i,k]-crossed[:,i,0]
                result['contrasts'][layout][kind]=dict(mean_difference=float((values-observed[i,0]).mean()),
                    video_and_seed_bootstrap_interval95=np.quantile(delta,[.025,.975]).tolist(),
                    seed_std_difference=float(values.std(ddof=1)-observed[i,0].std(ddof=1)),
                    n_positive_seeds=int(np.count_nonzero(values>observed[i,0])))
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--runs',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--head-comparison',action='store_true')
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cache=Path(config['matched_video_cache']);status=json.loads((cache/'status.json').read_text())
    if status['state']!='completed' or status['n_videos']!=19:raise ValueError('The video cache is incomplete')
    if json.loads((Path(args.runs)/'status.json').read_text())['state']!='completed':raise ValueError('The source runs are incomplete')
    source_identity=json.loads((Path(args.runs)/'feature-audit.json').read_text())['identity']
    cached_identity=json.loads((cache/'config.json').read_text())['identity']['source_identity']
    if source_identity!=cached_identity:raise ValueError('Source and video use different encoders or crop definitions')
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        heads={};checksums={}
        kinds=['max_prototype']+config['new_head_kinds'] if args.head_comparison else ['max_prototype']
        for layout in config['layouts']:
            for kind in kinds:
                for seed in config['seeds']:
                    name=f'{layout}__{kind}-s{seed}' if args.head_comparison else f'{layout}-s{seed}'
                    if args.head_comparison and kind=='max_prototype':path=Path(config['baseline_runs'])/f'{layout}-s{seed}'/'checkpoint.pt'
                    else:path=Path(args.runs)/name/'checkpoint.pt'
                    saved=torch.load(path,map_location='cpu',weights_only=True)
                    head=create_head(kind).cuda().eval().requires_grad_(False)
                    head.load_state_dict(saved['model']);heads[name]=head;checksums[name]=sha256(path)
        write_json(root/'config.json',dict(config=config,command=sys.argv,**git_state(),head_sha256=checksums,
            cache_config_sha256=sha256(cache/'config.json'),feature_precision='FP32',selection='source validation only'))
        cases=load_set(config['video_set'])['cases'];completed=[];frame_scores=[];frame_index=[]
        permutation_error=0.;duplication_error=0.;invariance_frames=0
        for case in cases:
            folder=cache/'cases'/case['id'];meta=json.loads((folder/'metadata.json').read_text())
            for name in ['local','global','valid']:
                if sha256(folder/f'{name}.npy')!=meta['files'][name]:raise ValueError('Video feature checksum changed')
            local=torch.from_numpy(np.load(folder/'local.npy')).cuda()
            global_value=torch.from_numpy(np.load(folder/'global.npy')).cuda()[:,None]
            valid=torch.from_numpy(np.load(folder/'valid.npy')).cuda();predictions={}
            for name,head in heads.items():
                layout=name.rsplit('-s',1)[0].split('__',1)[0];tokens=torch.cat([global_value,local[:,LAYOUTS.index(layout)]],1)
                probabilities=[]
                for ids in torch.arange(len(local),device='cuda').split(256):
                    logits=head(tokens[ids],valid[ids])
                    permuted=head(tokens[ids][:,[0,2,3,1]],valid[ids][:,[1,2,0]])
                    permutation_error=max(permutation_error,float((logits-permuted).abs().max().item()))
                    single=head(tokens[ids][:,:2],valid[ids][:,:1])
                    copies=torch.cat([tokens[ids][:,:1],tokens[ids][:,1:2].expand(-1,3,-1,-1)],1)
                    duplicate=head(copies,valid[ids][:,:1].expand(-1,3))
                    duplication_error=max(duplication_error,float((single-duplicate).abs().max().item()))
                    invariance_frames+=len(ids)
                    if not torch.isfinite(logits).all():raise ValueError('Non-finite scores')
                    probabilities.extend(logits.softmax(1)[:,1].cpu().tolist())
                predictions[name]=[prob if frame['reason']=='scored' else None for prob,frame in zip(probabilities,meta['frames'])]
            models={name:[] for name in heads}
            for index,segment in enumerate(case['segments']):
                segment=dict(index=index,start=parse_time(segment['start']),end=parse_time(segment['end']),label=segment['label'])
                ids=[i for i,row in enumerate(meta['frames']) if row['segment_index']==index]
                for name in heads:
                    frames=[dict(camera_probability=predictions[name][i],reason=meta['frames'][i]['reason']) for i in ids]
                    value=summarize_segment(segment,frames,.5)
                    original=case['segments'][index]
                    value.update(case_id=case['id'],review=case['review']['status'],training_overlap=case['training_overlap'],view=original.get('view','mixed'))
                    models[name].append(value)
            completed.append(dict(case_id=case['id'],models=models));report(root,completed,list(heads))
            for i,frame in enumerate(meta['frames']):
                frame_index.append({key:frame[key] for key in ['case_id','segment_index','t','label','reason','rgb_sha256']})
                frame_scores.append([predictions[name][i] if predictions[name][i] is not None else -1. for name in heads])
        models=json.loads((root/'report.json').read_text())['models']
        evidence=head_evidence(models,config) if args.head_comparison else controlled_evidence(models,config['seeds'],config['bootstrap_repeats'],config['minimum_effect'],config['required_positive_seeds'])
        write_json(root/'evidence.json',evidence)
        write_json(root/'structural-checks.json',dict(permutation_max_absolute_error=permutation_error,
            duplicated_view_max_absolute_error=duplication_error,n_frame_model_pairs=invariance_frames,
            statement='The classifier is invariant to local-view order. Repeating identical local tokens adds no information.',
            anatomical_semantics_verified=False))
        if permutation_error>2e-5 or duplication_error>2e-5:raise ValueError('Classifier invariance check failed')
        write_json(root/'frame-index.json',dict(models=list(heads),frames=frame_index))
        np.save(root/'frame-scores.npy',np.array(frame_scores,np.float32))
        write_json(root/'status.json',dict(state='completed',n_videos=len(completed),finished_at=now()))
        print(json.dumps(evidence,indent=2),flush=True)
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
