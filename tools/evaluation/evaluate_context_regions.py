"""Compare overview-preserving policies on identical cached development frames."""
import argparse
import json
import sys
import traceback
from pathlib import Path
import numpy as np
import torch
from camera_glasses.models.context_regions import ContextMeanLinear,POLICIES,layout_for
from camera_glasses.data.matched_regions import LAYOUTS
from camera_glasses.evaluation.video import summarize_segment,parse_time,git_state
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.training.input_regions import now
from tools.evaluation.compare_video_models import report
from tools.evaluation.evaluate_region_controls import macro_f1
from tools.evaluation.video_dataset import load_set
from tools.reporting.input_regions import common_segments


def evidence(models,config):
    seeds=config['seeds'];names=[f'{p}-s{s}' for p in POLICIES for s in seeds]
    matched=common_segments(models,names)
    cases=sorted({r['case_id'] for r in matched[names[0]]});positions={c:i for i,c in enumerate(cases)}
    if not cases:raise ValueError('No common decisions')
    matrices=np.zeros((len(names),len(cases),2,2),np.int64)
    for i,name in enumerate(names):
        for r in matched[name]:
            matrices[i,positions[r['case_id']],int(r['label']=='camera_glasses'),int(r['prediction']=='camera_glasses')]+=1
    cm=matrices.sum(1).reshape(len(POLICIES),len(seeds),2,2)
    observed=macro_f1(cm)
    rng=np.random.default_rng(20261130)
    counts=rng.multinomial(len(cases),np.full(len(cases),1/len(cases)),size=config['bootstrap_repeats'])
    samples=macro_f1(np.einsum('rv,mvij->rmij',counts,matrices)).reshape(-1,len(POLICIES),len(seeds))
    draws=rng.integers(0,len(seeds),(len(samples),len(seeds)))
    crossed=np.take_along_axis(samples,np.broadcast_to(draws[:,None,:],samples.shape),axis=2).mean(2)
    conditions={}
    for i,policy in enumerate(POLICIES):
        conditions[policy]=dict(mean=float(observed[i].mean()),std=float(observed[i].std(ddof=1)),
            by_seed={str(s):float(v) for s,v in zip(seeds,observed[i])},
            confusion_by_seed={str(s):v.tolist() for s,v in zip(seeds,cm[i])},
            camera_recall_mean=float((cm[i,:,1,1]/cm[i,:,1].sum(1)).mean()),
            ordinary_fpr_mean=float((cm[i,:,0,1]/cm[i,:,0].sum(1)).mean()))
    primary=crossed[:,2]-crossed[:,0]
    secondary=crossed[:,2]-crossed[:,3:].mean(1)
    def contrast(delta,by_seed):
        interval=np.quantile(delta,[.025,.975]).tolist()
        return dict(mean_difference=float(by_seed.mean()),video_and_seed_interval95=interval,
                    n_positive_seeds=int((by_seed>0).sum()),positive_interval=bool(interval[0]>0))
    return dict(conditions=conditions,primary=contrast(primary,observed[2]-observed[0]),
        secondary=contrast(secondary,observed[2]-observed[3:].mean(0)),
        n_videos=len(cases),n_common_binary_segments=len(matched[names[0]]),
        labels='provisional development labels; this is not an independent final test',
        actual_camera_location_claim='not verified',jetson_validation='pending')


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    parser.add_argument('--runs',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text())
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        cache=Path(config['matched_video_cache'])
        if json.loads((cache/'status.json').read_text())['state']!='completed':raise ValueError('Incomplete cache')
        if json.loads((Path(args.runs)/'status.json').read_text())['state']!='completed':raise ValueError('Incomplete training')
        source=json.loads((Path(args.runs)/'feature-audit.json').read_text())['identity']
        if source!=json.loads((cache/'config.json').read_text())['identity']['source_identity']:raise ValueError('Incompatible caches')
        heads={};checksums={}
        for policy in POLICIES:
            for seed in config['seeds']:
                name=f'{policy}-s{seed}'
                path=(Path(config['baseline_runs'])/f'anatomical__mean_linear-s{seed}' if policy=='local_all'
                      else Path(args.runs)/name)/'checkpoint.pt'
                head=ContextMeanLinear(policy).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
                heads[name]=head;checksums[name]=sha256(path)
        write_json(root/'config.json',dict(config=config,command=sys.argv,head_sha256=checksums,
                   cache_config_sha256=sha256(cache/'config.json'),**git_state()))
        completed=[];frame_index=[];frame_scores=[]
        for case in load_set(config['video_set'])['cases']:
            folder=cache/'cases'/case['id'];meta=json.loads((folder/'metadata.json').read_text())
            for name in ['global','local','valid']:
                if sha256(folder/f'{name}.npy')!=meta['files'][name]:raise ValueError('Feature checksum changed')
            global_value=torch.from_numpy(np.load(folder/'global.npy')).cuda()[:,None]
            local=torch.from_numpy(np.load(folder/'local.npy')).cuda()
            valid=torch.from_numpy(np.load(folder/'valid.npy')).cuda()
            predictions={}
            for name,head in heads.items():
                policy=name.rsplit('-s',1)[0]
                tokens=torch.cat([global_value,local[:,LAYOUTS.index(layout_for(policy))]],1)
                scores=[]
                for ids in torch.arange(len(local),device='cuda').split(256):
                    logits=head(tokens[ids],valid[ids])
                    if not torch.isfinite(logits).all():raise ValueError('Non-finite logits')
                    scores.extend(logits.softmax(1)[:,1].cpu().tolist())
                predictions[name]=[p if f['reason']=='scored' else None for p,f in zip(scores,meta['frames'])]
            models={name:[] for name in heads}
            for index,segment in enumerate(case['segments']):
                parsed=dict(index=index,start=parse_time(segment['start']),end=parse_time(segment['end']),label=segment['label'])
                ids=[i for i,f in enumerate(meta['frames']) if f['segment_index']==index]
                for name in heads:
                    frames=[dict(camera_probability=predictions[name][i],reason=meta['frames'][i]['reason']) for i in ids]
                    value=summarize_segment(parsed,frames,.5)
                    value.update(case_id=case['id'],review=case['review']['status'],training_overlap=case['training_overlap'],view=segment.get('view','mixed'))
                    models[name].append(value)
            completed.append(dict(case_id=case['id'],models=models));report(root,completed,list(heads))
            for i,f in enumerate(meta['frames']):
                frame_index.append({k:f[k] for k in ['case_id','segment_index','t','label','reason','rgb_sha256']})
                frame_scores.append([predictions[name][i] if predictions[name][i] is not None else -1 for name in heads])
        models=json.loads((root/'report.json').read_text())['models']
        previous=json.loads(Path(config['baseline_video']).read_text())['models']
        for seed in config['seeds']:
            now_segments=models[f'local_all-s{seed}']['segments']
            old=previous[f'anatomical__mean_linear-s{seed}']['segments']
            for a,b in zip(now_segments,old):
                if a!=b:raise ValueError('The reused baseline changed')
            if len(now_segments)!=len(old):raise ValueError('Segment count changed')
        write_json(root/'evidence.json',evidence(models,config))
        write_json(root/'frame-index.json',dict(models=list(heads),frames=frame_index))
        np.save(root/'frame-scores.npy',np.array(frame_scores,np.float32))
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_videos=len(completed),reused_baseline_exact=True))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
