"""Follow up a failed replacement without rewriting the first comparison."""
import argparse
import json
import sys
import traceback
from pathlib import Path
import numpy as np
import torch
from camera_glasses.models.context_regions import ContextMeanLinear,SUPPLEMENT_POLICIES
from camera_glasses.evaluation.video import summarize_segment,parse_time,git_state
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.training.input_regions import now
from tools.evaluation.compare_video_models import report
from tools.evaluation.video_dataset import load_set
from tools.reporting.input_regions import common_segments
from tools.evaluation.evaluate_region_controls import macro_f1


def supplement_evidence(models,seeds,repeats):
    policies=['local_all','context_edges']+SUPPLEMENT_POLICIES
    names=[f'{p}-s{s}' for p in policies for s in seeds]
    matched=common_segments(models,names)
    cases=sorted({r['case_id'] for r in matched[names[0]]});positions={c:i for i,c in enumerate(cases)}
    matrices=np.zeros((len(names),len(cases),2,2),np.int64)
    for i,name in enumerate(names):
        for r in matched[name]:
            matrices[i,positions[r['case_id']],int(r['label']=='camera_glasses'),int(r['prediction']=='camera_glasses')]+=1
    cm=matrices.sum(1).reshape(len(policies),len(seeds),2,2);values=macro_f1(cm)
    rng=np.random.default_rng(20261130)
    counts=rng.multinomial(len(cases),np.full(len(cases),1/len(cases)),size=repeats)
    samples=macro_f1(np.einsum('rv,mvij->rmij',counts,matrices)).reshape(-1,len(policies),len(seeds))
    draw=rng.integers(0,len(seeds),(repeats,len(seeds)))
    crossed=np.take_along_axis(samples,np.broadcast_to(draw[:,None,:],samples.shape),axis=2).mean(2)
    conditions={p:dict(mean=float(values[i].mean()),std=float(values[i].std(ddof=1)),
        by_seed={str(s):float(v) for s,v in zip(seeds,values[i])},
        confusion_by_seed={str(s):c.tolist() for s,c in zip(seeds,cm[i])}) for i,p in enumerate(policies)}
    contrasts={}
    for left,right in [('context_edges','edges_only'),('context_all','local_all'),('local_all','edges_only'),('bridge_only','local_all')]:
        a,b=policies.index(left),policies.index(right)
        contrasts[f'{left} minus {right}']=dict(mean_difference=float((values[a]-values[b]).mean()),
            video_and_seed_interval95=np.quantile(crossed[:,a]-crossed[:,b],[.025,.975]).tolist())
    return dict(conditions=conditions,contrasts=contrasts,n_videos=len(cases),n_common_binary_segments=len(matched[names[0]]),
                role='Post-result follow-up; provisional development labels; no lens identity proof')


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--runs',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        if sha256(config['previous_evidence_file'])!=config['previous_evidence_sha256']:raise ValueError('First result changed')
        if json.loads((Path(args.runs)/'status.json').read_text())['state']!='completed':raise ValueError('Training incomplete')
        cache=Path(config['matched_video_cache'])
        source=json.loads((Path(args.runs)/'feature-audit.json').read_text())['identity']
        if source!=json.loads((cache/'config.json').read_text())['identity']['source_identity']:raise ValueError('Incompatible features')
        heads={};checksums={}
        for policy in SUPPLEMENT_POLICIES:
            for seed in config['seeds']:
                name=f'{policy}-s{seed}';path=Path(args.runs)/name/'checkpoint.pt'
                head=ContextMeanLinear(policy).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
                heads[name]=head;checksums[name]=sha256(path)
        write_json(root/'config.json',dict(config=config,command=sys.argv,checkpoint_sha256=checksums,**git_state()))
        completed=[]
        for case in load_set(config['video_set'])['cases']:
            folder=cache/'cases'/case['id'];meta=json.loads((folder/'metadata.json').read_text())
            for key in ['local','global','valid']:
                if sha256(folder/f'{key}.npy')!=meta['files'][key]:raise ValueError('Feature values changed')
            tokens=torch.cat([torch.from_numpy(np.load(folder/'global.npy'))[:,None],torch.from_numpy(np.load(folder/'local.npy')[:,0])],1).cuda()
            valid=torch.from_numpy(np.load(folder/'valid.npy')).cuda();predictions={}
            for name,head in heads.items():
                scores=[]
                for ids in torch.arange(len(tokens),device='cuda').split(256):scores.extend(head(tokens[ids],valid[ids]).softmax(1)[:,1].cpu().tolist())
                predictions[name]=[s if f['reason']=='scored' else None for s,f in zip(scores,meta['frames'])]
            models={name:[] for name in heads}
            for index,segment in enumerate(case['segments']):
                ids=[i for i,f in enumerate(meta['frames']) if f['segment_index']==index]
                parsed=dict(index=index,start=parse_time(segment['start']),end=parse_time(segment['end']),label=segment['label'])
                for name in heads:
                    value=summarize_segment(parsed,[dict(camera_probability=predictions[name][i],reason=meta['frames'][i]['reason']) for i in ids],.5)
                    value.update(case_id=case['id'],review=case['review']['status'],training_overlap=case['training_overlap'],view=segment.get('view','mixed'))
                    models[name].append(value)
            completed.append(dict(case_id=case['id'],models=models));report(root,completed,list(heads))
        models=json.loads((root/'report.json').read_text())['models']
        first=json.loads(Path(config['previous_report']).read_text())['models']
        for p in ['local_all','context_edges']:
            for s in config['seeds']:models[f'{p}-s{s}']=first[f'{p}-s{s}']
        write_json(root/'evidence.json',supplement_evidence(models,config['seeds'],config['bootstrap_repeats']))
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_videos=len(completed)))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
