"""Measure independent user-marked components without calling ambiguous labels truth."""
import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.matched_regions import crop_layouts
from camera_glasses.data.image_transforms import MEAN_RGB
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.stable_region_heads import create_head
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.evaluation.video import git_state
from camera_glasses.training.input_regions import now


def project_box(box,crop):
    if crop is None:return None
    x0=max(box[0],crop[0]);y0=max(box[1],crop[1]);x1=min(box[2],crop[2]);y1=min(box[3],crop[3])
    if x1<=x0 or y1<=y0:return None
    mapped=[math.floor((x0-crop[0])*112/(crop[2]-crop[0])),math.floor((y0-crop[1])*112/(crop[3]-crop[1])),
            math.ceil((x1-crop[0])*112/(crop[2]-crop[0])),math.ceil((y1-crop[1])*112/(crop[3]-crop[1]))]
    return [max(0,mapped[0]),max(0,mapped[1]),min(112,mapped[2]),min(112,mapped[3])]


def intersects(a,b):
    return b is not None and min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def descriptor(image,box):
    x0,y0,x1,y1=box;gray=cv2.cvtColor(image.transpose(1,2,0),cv2.COLOR_RGB2GRAY)[y0:y1,x0:x1]
    return np.array([gray.mean()/255,gray.std()/128,np.log1p(cv2.Laplacian(gray,cv2.CV_64F).var())/10])


def controls(image,target,excluded,key,count=10):
    width,height=target[2]-target[0],target[3]-target[1]
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
    candidates=[];seen=set()
    for _ in range(2048):
        x=int(rng.integers(0,113-width));y=int(rng.integers(0,113-height));box=[x,y,x+width,y+height]
        if (x,y) in seen or any(intersects(box,other) for other in excluded):continue
        seen.add((x,y));candidates.append(box)
        if len(candidates)==128:break
    if len(candidates)<count:raise ValueError('Insufficient non-component control positions')
    actual=descriptor(image,target);descriptors=np.stack([descriptor(image,box) for box in candidates])
    distance=np.linalg.norm((descriptors-actual)/np.maximum(descriptors.std(0),.05),axis=1)
    chosen=np.argsort(distance)[:count]
    return candidates[:count],[candidates[i] for i in chosen]


def replace(image,box,mode):
    result=image.copy();x0,y0,x1,y1=box
    if mode=='mean':result[:,y0:y1,x0:x1]=MEAN_RGB[:,None,None]
    else:
        blurred=cv2.GaussianBlur(image.transpose(1,2,0),(15,15),0).transpose(2,0,1)
        result[:,y0:y1,x0:x1]=blurred[:,y0:y1,x0:x1]
    return result


def summarize(rows,seeds):
    result={}
    # Only this family has a cited one-camera versus capture-LED reference here.
    for kind in ['max_prototype','mean_linear']:
        result[kind]={}
        for mode in ['mean','blur']:
            selected=[r for r in rows if r['case_id'].startswith('rayban-meta-') and r['mode']==mode and r['kind']==kind]
            cases=sorted({r['case_id'] for r in selected})
            if not cases:
                result[kind][mode]=dict(state='insufficient data');continue
            lower=np.zeros((len(cases),len(seeds)));upper=lower.copy()
            for i,case in enumerate(cases):
                for j,seed in enumerate(seeds):
                    values=[r for r in selected if r['case_id']==case and r['seed']==seed]
                    lower[i,j]=np.mean([r['lower_effect'] for r in values]);upper[i,j]=np.mean([r['upper_effect'] for r in values])
            rng=np.random.default_rng(20261130);low=[];high=[]
            for _ in range(2000):
                ci=rng.integers(0,len(cases),len(cases));si=rng.integers(0,len(seeds),len(seeds))
                low.append(lower[np.ix_(ci,si)].mean());high.append(upper[np.ix_(ci,si)].mean())
            interval=[float(np.quantile(low,.025)),float(np.quantile(high,.975))]
            result[kind][mode]=dict(n_videos=len(cases),mean_lower_bound=float(lower.mean()),mean_upper_bound=float(upper.mean()),
                uncertainty_and_assignment_interval95=interval,
                positive_for_every_candidate_assignment=bool(interval[0]>0),
                assumptions=['the product is the referenced Ray-Ban Meta family','exactly one marked candidate is the camera',
                             'the user boxes contain the complete visible camera aperture'],
                actual_camera_assignment_verified=False)
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--follow-runs',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    review=Path(config['matched_video_cache'])/'review'
    metadata={r['sample_id']:r for r in json.loads((review/'metadata.json').read_text())['rows']}
    snapshot=(review/'annotations.jsonl').read_bytes();annotations={}
    for line in snapshot.decode().splitlines():
        a=json.loads(line);annotations[a['sample_id']]=a
    (output/'private-annotation-snapshot.jsonl').write_bytes(snapshot)
    write_json(output/'status.json',dict(state='running',started_at=now()))
    torch.set_num_threads(4);cv2.setNumThreads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    teacher=TeacherForInference(config).cuda().eval().requires_grad_(False);heads={}
    for kind in ['max_prototype','mean_linear']:
        for seed in config['seeds']:
            path=Path(config['baseline_runs'])/f'anatomical-s{seed}'/'checkpoint.pt' if kind=='max_prototype' else Path(args.follow_runs)/f'anatomical__mean_linear-s{seed}'/'checkpoint.pt'
            head=create_head(kind).cuda().eval().requires_grad_(False)
            head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);heads[kind,seed]=head
    rows=[];skipped=[]
    for sid,annotation in annotations.items():
        meta=metadata[sid];objects=annotation['objects']
        if annotation['visibility']!='visible' or not objects or meta['geometry'] is None:
            skipped.append(dict(sample_id=sid,reason='not visibly marked or geometry missing'));continue
        with Image.open(meta['path']) as original:image=original.convert('RGB')
        if hashlib.sha256(np.asarray(image).tobytes()).hexdigest()!=meta['rgb_sha256']:raise ValueError('Reviewed image changed')
        _,transform=letterbox(image,224)
        layouts,valid,_,boxes=crop_layouts(image,meta['geometry'],transform,sid)
        if not valid.sum():
            skipped.append(dict(sample_id=sid,reason='no valid local input; global fallback excluded from this assay'));continue
        parts=layouts['anatomical'];valid_t=torch.from_numpy(valid[None]).cuda()
        base_local=teacher.encode(torch.from_numpy(parts).cuda()).reshape(1,3,16,384)
        base_tokens=torch.cat([torch.zeros((1,1,16,384),device='cuda'),base_local],1)
        projected=[[project_box(o['box'],box) for box in boxes['anatomical']] for o in objects]
        for mode in ['mean','blur']:
            candidate_effects={key:[] for key in heads}
            for index,locations in enumerate(projected):
                variants=[parts.copy() for _ in range(21)]
                try:
                    for part,box in enumerate(locations):
                        if box is None:continue
                        excluded=[items[part] for items in projected]
                        random,texture=controls(parts[part],box,excluded,f'{sid}:{index}:{part}')
                        variants[0][part]=replace(parts[part],box,mode)
                        for i,control in enumerate(random+texture,1):variants[i][part]=replace(parts[part],control,mode)
                except ValueError:
                    skipped.append(dict(sample_id=sid,component=index,reason='insufficient matched controls'));continue
                values=np.stack(variants)
                encoded=teacher.encode(torch.from_numpy(values.reshape(-1,3,112,112)).cuda()).reshape(21,3,16,384)
                altered=torch.cat([torch.zeros((21,1,16,384),device='cuda'),encoded],1)
                for key,head in heads.items():
                    base=head(base_tokens,valid_t);logits=head(altered,valid_t.expand(21,-1))
                    base_margin=float((base[0,1]-base[0,0]).item());margins=(logits[:,1]-logits[:,0]).cpu().numpy()
                    # Drop beyond equally sized, texture-matched non-component controls.
                    effect=float(margins[11:].mean()-margins[0])
                    candidate_effects[key].append(dict(component=index,excess_drop=effect,
                        actual_drop=base_margin-float(margins[0]),random_drop=base_margin-float(margins[1:11].mean()),
                        texture_drop=base_margin-float(margins[11:].mean()),baseline_score=float(base.softmax(1)[0,1].item()),
                        touches_local_input=any(box is not None for box in locations)))
            for (kind,seed),effects in candidate_effects.items():
                if len(effects)!=len(objects):continue
                rows.append(dict(sample_id=sid,case_id=meta['case_id'],time=meta['time'],annotation_status=annotation['status'],
                    kind=kind,seed=seed,mode=mode,candidate_effects=effects,
                    lower_effect=min(e['excess_drop'] for e in effects),upper_effect=max(e['excess_drop'] for e in effects)))
    write_json(output/'effects.json',dict(rows=rows,skipped=skipped,annotation_snapshot_sha256=hashlib.sha256(snapshot).hexdigest()))
    write_json(output/'summary.json',dict(conditional_bounds=summarize(rows,config['seeds']),
        reference_urls=['https://www.ray-ban.com/global/c/frequently-asked-questions-ray-ban-meta-smart-glasses'],
        protocol_role='post-hoc development analysis; no independent confirmatory test',
        command=sys.argv,python=platform.python_version(),torch_version=torch.__version__,
        config_sha256=sha256(args.config),
        n_user_records=len(annotations),n_reference_confirmed=sum(a['status']=='confirmed' for a in annotations.values()),
        no_annotations_relabelled=True,actual_lens_identity_verified=False,
        interpretation='Conditional partial identification; not verified camera ground truth.',**git_state()))
    write_json(output/'status.json',dict(state='completed',finished_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))


if __name__=='__main__':main()
