"""Assess appearance dependence after the small-region assay was recorded."""
import argparse
import json
import sys
import traceback
from pathlib import Path
import cv2
import numpy as np
import torch
from camera_glasses.models.context_regions import ContextMeanLinear
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.data.image_transforms import MEAN_RGB
from camera_glasses.evaluation.video import git_state,summarize_segment,parse_time
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.training.input_regions import now
from tools.evaluation.video_dataset import load_set
from tools.evaluation.compare_video_models import report
from tools.reporting.input_regions import common_segments
from tools.evaluation.evaluate_region_controls import macro_f1


def appearance(image,condition,config):
    if condition=='original':return image.copy()
    if condition=='flat':return np.broadcast_to(MEAN_RGB[:,None,None],image.shape).copy()
    value=image.transpose(1,2,0)
    if condition=='grayscale':value=cv2.cvtColor(cv2.cvtColor(value,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    elif condition=='blur':value=cv2.GaussianBlur(value,(config['blur_kernel'],config['blur_kernel']),config['blur_sigma'])
    else:raise ValueError(condition)
    return value.transpose(2,0,1).copy()


def evidence(models,config):
    conditions=config['conditions'];seeds=config['seeds'];kinds=['local_all','bridge_only']
    names=[f'{k}/{c}-s{s}' for k in kinds for c in conditions for s in seeds]
    matched=common_segments(models,names);cases=sorted({r['case_id'] for r in matched[names[0]]})
    positions={c:i for i,c in enumerate(cases)};matrices=np.zeros((len(names),len(cases),2,2),np.int64)
    for i,name in enumerate(names):
        for r in matched[name]:matrices[i,positions[r['case_id']],int(r['label']=='camera_glasses'),int(r['prediction']=='camera_glasses')]+=1
    cm=matrices.sum(1).reshape(2,len(conditions),len(seeds),2,2);observed=macro_f1(cm)
    rng=np.random.default_rng(20261130);repeats=config['bootstrap_repeats']
    counts=rng.multinomial(len(cases),np.full(len(cases),1/len(cases)),size=repeats)
    samples=macro_f1(np.einsum('rv,mvij->rmij',counts,matrices)).reshape(repeats,2,len(conditions),len(seeds))
    draws=rng.integers(0,len(seeds),(repeats,len(seeds)))
    crossed=np.take_along_axis(samples,np.broadcast_to(draws[:,None,None,:],samples.shape),axis=3).mean(3)
    output={}
    q=.05/(2*config['comparison_family_size'])
    for k,kind in enumerate(kinds):
        values={};contrasts={}
        for i,condition in enumerate(conditions):
            values[condition]=dict(mean=float(observed[k,i].mean()),std=float(observed[k,i].std(ddof=1)),
                by_seed={str(s):float(v) for s,v in zip(seeds,observed[k,i])},
                confusion_by_seed={str(s):v.tolist() for s,v in zip(seeds,cm[k,i])},
                camera_recall_mean=float((cm[k,i,:,1,1]/cm[k,i,:,1].sum(1)).mean()),
                ordinary_fpr_mean=float((cm[k,i,:,0,1]/cm[k,i,:,0].sum(1)).mean()))
            if i:
                delta=crossed[:,k,i]-crossed[:,k,0]
                contrasts[condition]=dict(mean_difference=float((observed[k,i]-observed[k,0]).mean()),
                    interval95=np.quantile(delta,[.025,.975]).tolist(),family_adjusted_bootstrap_interval=np.quantile(delta,[q,1-q]).tolist())
        output[kind]=dict(conditions=values,contrasts=contrasts)
    return dict(models=output,n_videos=len(cases),n_common_binary_segments=len(matched[names[0]]),
                domain='same provisional development videos; not an independent final evaluation',
                role='post-result appearance sensitivity and positive responsiveness control',jetson_validation='pending')


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        if sha256(config['previous_evidence_file'])!=config['previous_evidence_sha256']:raise ValueError('Small-region result changed')
        torch.set_num_threads(4);cv2.setNumThreads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        teacher=TeacherForInference(config).cuda().eval().requires_grad_(False);heads={};head_hashes={}
        for kind in ['local_all','bridge_only']:
            for seed in config['seeds']:
                folder=Path(config['baseline_runs'])/f'anatomical__mean_linear-s{seed}' if kind=='local_all' else Path(config['bridge_runs'])/f'bridge_only-s{seed}'
                path=folder/'checkpoint.pt';head=ContextMeanLinear(kind).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
                heads[kind,seed]=head;head_hashes[f'{kind}-s{seed}']=sha256(path)
        names=[f'{k}/{c}-s{s}' for k in ['local_all','bridge_only'] for c in config['conditions'] for s in config['seeds']]
        cache=Path(config['matched_video_cache'])
        write_json(root/'config.json',dict(config=config,command=sys.argv,**git_state(),torch=torch.__version__,
                   device=torch.cuda.get_device_name(),head_sha256=head_hashes,cache_config_sha256=sha256(cache/'config.json'),
                   encoder_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors')))
        completed=[];max_error=0.;baseline_reports={
            'local_all':json.loads(Path(config['baseline_video']).read_text())['models'],
            'bridge_only':json.loads(Path('/mnt/data/ai-glasses-research/runs/coverage-preserving-followup-evaluation-20261130/report.json').read_text())['models']}
        for case in load_set(config['video_set'])['cases']:
            folder=cache/'cases'/case['id'];meta=json.loads((folder/'metadata.json').read_text())
            for key in ['local','semantic_pixels','valid','global']:
                if sha256(folder/f'{key}.npy')!=meta['files'][key]:raise ValueError('Feature or pixel values changed')
            old=torch.from_numpy(np.load(folder/'local.npy')[:,0]).cuda();pixels=np.load(folder/'semantic_pixels.npy')[:,1]
            valid=torch.from_numpy(np.load(folder/'valid.npy')).cuda();global_value=torch.from_numpy(np.load(folder/'global.npy')).cuda()[:,None]
            predictions={};variants={}
            for condition in config['conditions']:
                encoded=[]
                batch_size=config['reencoding_batch_size']
                for begin in range(0,len(pixels),batch_size):
                    images=np.stack([appearance(image,condition,config) for image in pixels[begin:begin+batch_size]])
                    n=len(images)
                    if n<batch_size:images=np.concatenate([images,np.repeat(images[-1:],batch_size-n,axis=0)])
                    encoded.append(teacher.encode(torch.from_numpy(images).cuda())[:n])
                central=torch.cat(encoded)
                if condition=='original':
                    scored=torch.tensor([f['reason']=='scored' for f in meta['frames']],device='cuda')
                    if scored.any():max_error=max(max_error,float((central[scored]-old[scored,1]).abs().max()))
                    central=old[:,1]
                local=old.clone();local[:,1]=central;tokens=torch.cat([global_value,local],1)
                variants[condition]=central.cpu().numpy()
                for (kind,seed),head in heads.items():
                    scores=[]
                    for ids in torch.arange(len(tokens),device='cuda').split(256):scores.extend(head(tokens[ids],valid[ids]).softmax(1)[:,1].cpu().tolist())
                    predictions[f'{kind}/{condition}-s{seed}']=[p if f['reason']=='scored' else None for p,f in zip(scores,meta['frames'])]
            private=root/'private-features'/case['id'];private.mkdir(parents=True)
            np.save(private/'central.npy',np.stack([variants[c] for c in config['conditions']],1))
            models={name:[] for name in names}
            for index,segment in enumerate(case['segments']):
                ids=[i for i,f in enumerate(meta['frames']) if f['segment_index']==index]
                parsed=dict(index=index,start=parse_time(segment['start']),end=parse_time(segment['end']),label=segment['label'])
                for name in names:
                    value=summarize_segment(parsed,[dict(camera_probability=predictions[name][i],reason=meta['frames'][i]['reason']) for i in ids],.5)
                    value.update(case_id=case['id'],review=case['review']['status'],training_overlap=case['training_overlap'],view=segment.get('view','mixed'))
                    models[name].append(value)
            completed.append(dict(case_id=case['id'],models=models));report(root,completed,names)
            print(f"Appearance {len(completed)}/19: {case['id']}",flush=True)
        result=json.loads((root/'report.json').read_text())['models']
        for kind in ['local_all','bridge_only']:
            for seed in config['seeds']:
                previous=f'anatomical__mean_linear-s{seed}' if kind=='local_all' else f'bridge_only-s{seed}'
                if result[f'{kind}/original-s{seed}']['segments']!=baseline_reports[kind][previous]['segments']:raise ValueError('Original baseline changed')
        write_json(root/'reencoding-check.json',dict(max_absolute_feature_error=max_error,baseline_segments_exact=True))
        if max_error>1e-4:raise ValueError('Reencoded original central features differ excessively')
        write_json(root/'evidence.json',evidence(result,config))
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_videos=len(completed)))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
