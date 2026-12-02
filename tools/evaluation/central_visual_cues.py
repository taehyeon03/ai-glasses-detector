"""Mask fixed, visually reviewed region candidates and matched controls."""
import argparse
import hashlib
import itertools
import json
import platform
import sys
import traceback
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.matched_regions import crop_layouts
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.context_regions import ContextMeanLinear
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.evaluation.video import git_state
from camera_glasses.training.input_regions import now
from tools.evaluation.annotated_component_effects import controls,replace

REGIONS=['bridge_region','rim_region','optical_lens_region']


def summarize(rows,config):
    output={};seeds=config['seeds'];repeats=config['bootstrap_repeats']
    quantiles=[.05/(2*config['primary_comparison_family_size']),1-.05/(2*config['primary_comparison_family_size'])]
    for label in [1,0]:
        selected=[r for r in rows if r['label']==label]
        cases=sorted({r['case_id'] for r in selected})
        output[str(label)]={}
        if not cases:continue
        names=[(model,region,mode) for model in ['local_all','bridge_only'] for mode in ['mean','blur'] for region in REGIONS]
        values=np.zeros((len(names),len(cases),len(seeds)))
        probability_drop=values.copy();raw_drop=values.copy()
        for i,(model,region,mode) in enumerate(names):
            for j,case in enumerate(cases):
                for k,seed in enumerate(seeds):
                    subset=[r for r in selected if (r['model'],r['region'],r['mode'],r['case_id'],r['seed'])==(model,region,mode,case,seed)]
                    if not subset:raise ValueError('Unpaired region or seed support')
                    values[i,j,k]=np.mean([r['texture_excess_margin_drop'] for r in subset])
                    probability_drop[i,j,k]=np.mean([r['target_probability_drop'] for r in subset])
                    raw_drop[i,j,k]=np.mean([r['target_margin_drop'] for r in subset])
        rng=np.random.default_rng(20261130)
        case_draws=rng.integers(0,len(cases),(repeats,len(cases)))
        seed_draws=rng.integers(0,len(seeds),(repeats,len(seeds)))
        boot=np.empty((repeats,len(names)))
        for i,v in enumerate(values):boot[:,i]=v[case_draws[:,:,None],seed_draws[:,None,:]].mean((1,2))
        effects={}
        for i,(model,region,mode) in enumerate(names):
            effects[f'{model}/{region}/{mode}']=dict(mean=float(values[i].mean()),
                interval95=np.quantile(boot[:,i],[.025,.975]).tolist(),
                family_adjusted_bootstrap_interval=np.quantile(boot[:,i],quantiles).tolist(),
                raw_margin_drop_mean=float(raw_drop[i].mean()),target_probability_drop_mean=float(probability_drop[i].mean()),
                n_videos=len(cases),n_frames=len({r['sample_id'] for r in selected}),
                by_seed={str(s):float(values[i,:,k].mean()) for k,s in enumerate(seeds)})
        contrasts={}
        for model in ['local_all','bridge_only']:
            for mode in ['mean','blur']:
                for a,b in itertools.combinations(REGIONS,2):
                    i,j=names.index((model,a,mode)),names.index((model,b,mode))
                    delta=boot[:,i]-boot[:,j]
                    contrasts[f'{model}/{a} minus {b}/{mode}']=dict(mean=float((values[i]-values[j]).mean()),
                        interval95=np.quantile(delta,[.025,.975]).tolist(),
                        family_adjusted_bootstrap_interval=np.quantile(delta,quantiles).tolist())
        output[str(label)]=dict(effects=effects,contrasts=contrasts,n_videos=len(cases),
                               n_frames=len({r['sample_id'] for r in selected}),
                               primary=label==1)
    return dict(by_label=output,primary_family_size=config['primary_comparison_family_size'],
        adjusted_interval_coverage=1-.05/config['primary_comparison_family_size'],
        unit='true-class logit margin drop beyond texture-matched controls; average frames within video first',
        annotation_status='assistant visual candidates, not human-confirmed component ground truth',
        interpretation='local region-neighborhood perturbations; not complete-component removal or a lens detector')


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        torch.set_num_threads(4);cv2.setNumThreads(2)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        annotations=json.loads(Path(config['region_annotations']).read_text())
        prepared=json.loads((Path(config['prepared_crops'])/'metadata.json').read_text())
        review=Path(config['matched_video_cache'])/'review'
        if sha256(review/'metadata.json')!=prepared['source_metadata_sha256']:raise ValueError('Review metadata changed')
        metadata={r['sample_id']:r for r in json.loads((review/'metadata.json').read_text())['rows']}
        teacher=TeacherForInference(config).cuda().eval().requires_grad_(False)
        heads={};head_hashes={}
        for model in ['local_all','bridge_only']:
            for seed in config['seeds']:
                folder=Path(config['baseline_runs'])/f'anatomical__mean_linear-s{seed}' if model=='local_all' else Path(config['bridge_runs'])/f'bridge_only-s{seed}'
                path=folder/'checkpoint.pt';head=ContextMeanLinear(model).cuda().eval().requires_grad_(False)
                head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
                heads[model,seed]=head;head_hashes[f'{model}-s{seed}']=sha256(path)
        write_json(root/'config.json',dict(config=config,command=sys.argv,**git_state(),python=platform.python_version(),
                   torch=torch.__version__,device=torch.cuda.get_device_name(),encoder_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),
                   region_annotations_sha256=sha256(config['region_annotations']),head_sha256=head_hashes))
        rows=[];design=[]
        for annotation in annotations['records']:
            if annotation['state']!='complete_three_regions':continue
            sid=annotation['sample_id'];meta=metadata[sid]
            with Image.open(meta['path']) as original:image=original.convert('RGB')
            if hashlib.sha256(np.asarray(image).tobytes()).hexdigest()!=meta['rgb_sha256']:raise ValueError('Original RGB changed')
            _,transform=letterbox(image,224)
            layouts,valid,_,_=crop_layouts(image,meta['geometry'],transform,sid);parts=layouts['anatomical']
            if not valid[1]:raise ValueError('Central view missing')
            if hashlib.sha256(parts[1].transpose(1,2,0).tobytes()).hexdigest()!=annotation['crop_sha256']:raise ValueError('Annotated central pixels changed')
            valid_t=torch.from_numpy(valid[None]).cuda()
            local=teacher.encode(torch.from_numpy(parts).cuda()).reshape(1,3,16,384)
            tokens=torch.cat([torch.zeros((1,1,16,384),device='cuda'),local],1)
            base={key:head(tokens,valid_t) for key,head in heads.items()}
            sign=1 if meta['label']==1 else -1
            for region,box in annotation['regions'].items():
                if (box[2]-box[0])*(box[3]-box[1])!=config['mask_area']:raise ValueError('Unmatched target areas')
                random,texture=controls(parts[1],box,[box],f'{sid}:{region}:central-cues')
                design.append(dict(sample_id=sid,region=region,target=box,random_controls=random,texture_controls=texture))
                for mode in ['mean','blur']:
                    central=np.stack([replace(parts[1],b,mode) for b in [box]+random+texture])
                    encoded=teacher.encode(torch.from_numpy(central).cuda())
                    altered=tokens.expand(21,-1,-1,-1).clone();altered[:,2]=encoded
                    for (model,seed),head in heads.items():
                        logits=head(altered,valid_t.expand(21,-1));margin=sign*(logits[:,1]-logits[:,0])
                        if not torch.isfinite(logits).all():raise ValueError('Non-finite logits')
                        base_margin=float(sign*(base[model,seed][0,1]-base[model,seed][0,0]))
                        truth=meta['label'];base_prob=float(base[model,seed].softmax(1)[0,truth]);probs=logits.softmax(1)[:,truth]
                        rows.append(dict(sample_id=sid,case_id=meta['case_id'],index=annotation['index'],label=truth,
                            model=model,seed=seed,region=region,mode=mode,
                            baseline_true_probability=base_prob,target_probability_drop=base_prob-float(probs[0]),
                            target_margin_drop=base_margin-float(margin[0]),
                            random_control_margin_drop=base_margin-float(margin[1:11].mean()),
                            texture_control_margin_drop=base_margin-float(margin[11:].mean()),
                            random_excess_margin_drop=float(margin[1:11].mean()-margin[0]),
                            texture_excess_margin_drop=float(margin[11:].mean()-margin[0])))
            print(f"Analyzed {annotation['index']:02d}: {meta['case_id']}",flush=True)
        write_json(root/'effects.json',dict(rows=rows))
        write_json(root/'mask-design.json',dict(rows=design))
        write_json(root/'evidence.json',summarize(rows,config))
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_frames=len({r['sample_id'] for r in rows}),n_effect_rows=len(rows)))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
