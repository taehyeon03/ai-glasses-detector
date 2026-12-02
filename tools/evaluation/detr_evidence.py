"""Evaluate frozen DETR on shared videos and source-level removal maps."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from camera_glasses.data.aspect_ratio import letterbox,original_box
from camera_glasses.data.image_transforms import PARTS,add_bridge_region
from camera_glasses.evaluation.lens_interventions import intervene
from camera_glasses.evaluation.region_scan import grid_boxes
from camera_glasses.experiments.records import provenance,sha256,write_json
from camera_glasses.models.glasses_detr import build_model,image_scores,normalized
from camera_glasses.training.input_regions import now
from tools.evaluation.score_video_windows import score_dataset


def prepare(rgb,size):
    image=Image.fromarray(rgb);pixels,t=letterbox(image,size)
    mask=np.zeros((size,size),np.uint8)
    width=round(image.width*t['scale_x']);height=round(image.height*t['scale_y'])
    mask[t['top']:t['top']+height,t['left']:t['left']+width]=1
    return pixels.transpose(2,0,1).copy(),mask


@torch.no_grad()
def predict(model,pixels,masks,batch_size=32):
    logits=[];boxes=[]
    for start in range(0,len(pixels),batch_size):
        x=np.stack(pixels[start:start+batch_size]);m=np.stack(masks[start:start+batch_size]);n=len(x)
        if n<batch_size:
            x=np.concatenate([x,np.repeat(x[:1],batch_size-n,axis=0)])
            m=np.concatenate([m,np.repeat(m[:1],batch_size-n,axis=0)])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(pixel_values=normalized(torch.from_numpy(x).cuda()),pixel_mask=torch.from_numpy(m).cuda())
        logits.append(out.logits[:n].float());boxes.append(out.pred_boxes[:n].float())
    return torch.cat(logits),torch.cat(boxes)


def box_iou(a,b):
    lo=torch.maximum(a[...,:2]-a[...,2:]/2,b[:2]-b[2:]/2)
    hi=torch.minimum(a[...,:2]+a[...,2:]/2,b[:2]+b[2:]/2)
    intersection=(hi-lo).clamp(min=0).prod(-1)
    return intersection/(a[...,2:].prod(-1)+b[2:].prod()-intersection).clamp(min=1e-12)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        torch.set_num_threads(6)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        training=checkpoint['config'];model=build_model(training,False).cuda().eval();model.load_state_dict(checkpoint['model'])
        record=provenance(config);record.update(checkpoint_sha256=sha256(args.checkpoint),selected_training_epoch=checkpoint['best_epoch'],torch=torch.__version__,device=torch.cuda.get_device_name())
        record.update(video_datasets_sha256={p:sha256(p) for p in config['video_datasets']},frontal_selection_sha256=sha256(config['frontal_selection']),source_manifest_sha256=sha256(config['scan_manifest']))
        write_json(root/'provenance.json',record);write_json(root/'config.json',config)
        # Always preserve all frames/windows. The fixed frontal subset is scored separately.
        video_rows=[];video_windows=[];video_frames=[]
        for entry in config['video_datasets']:
            path=Path(entry);data=json.loads(path.read_text());predictions=[]
            for start in range(0,len(data['frames']),32):
                frames=data['frames'][start:start+32];pixels=[];masks=[]
                for f in frames:
                    rgb=np.asarray(Image.open(path.parent/f['path']).convert('RGB'))
                    if hashlib.sha256(rgb.tobytes()).hexdigest()!=f['rgb_sha256']:raise ValueError('Shared video RGB changed')
                    x,m=prepare(rgb,training['image_size']);pixels.append(x);masks.append(m)
                logits,boxes=predict(model,pixels,masks);scores,_,_,objectness=image_scores(logits,boxes)
                for i,f in enumerate(frames):
                    predictions.append(dict(frame_id=f['frame_id'],rgb_sha256=f['rgb_sha256'],camera_score=float(scores[i]),objectness=float(objectness[i])))
            video_rows.extend(predictions);video_windows.extend(data['windows']);video_frames.extend(data['frames'])
            write_json(root/(path.parent.name+'-video-report.json'),score_dataset(data,predictions))
        combined=dict(fps=5,window_seconds=2,required_frames=10,windows=video_windows,frames=video_frames,label_status='provisional development labels; no independent final test')
        if len({f['frame_id'] for f in video_frames})!=len(video_frames):raise ValueError('Video datasets overlap')
        selected=set(json.loads(Path(config['frontal_selection']).read_text())['inspection_ids'])
        windows=[w for w in video_windows if w['inspection_id'] in selected]
        if {w['inspection_id'] for w in windows}!=selected:raise ValueError('Missing frontal windows')
        wanted={key for w in windows for key in w['frames']}
        front=dict(combined,windows=windows,frames=[f for f in video_frames if f['frame_id'] in wanted])
        write_json(root/'frontal-video-report.json',score_dataset(front,[r for r in video_rows if r['frame_id'] in wanted]))
        with (root/'video-predictions.jsonl').open('w') as out:
            for row in video_rows:out.write(json.dumps(row)+'\n')
        print('Shared videos scored',flush=True)
        manifest=json.loads(Path(config['scan_manifest']).read_text())
        review=Path(config['review_root']);metadata={r['sample_id']:r for r in json.loads((review/'metadata.json').read_text())['rows']}
        if sha256(review/'metadata.json')!=manifest['metadata_sha256']:raise ValueError('Metadata snapshot changed')
        write_json(root/'source-manifest.json',manifest)
        designs=[]
        with (root/'predictions.jsonl').open('x') as output:
            for source in manifest['records']:
                sid=source['sample_id'];meta=metadata[sid]
                rgb=np.asarray(Image.open(meta['path']).convert('RGB'))
                if hashlib.sha256(rgb.tobytes()).hexdigest()!=source['rgb_sha256']:raise ValueError('Source RGB changed')
                base,mask=prepare(rgb,training['image_size']);specs=[dict(name='original'),dict(name='identity')];inputs=[base,base.copy()]
                _,t=letterbox(Image.fromarray(rgb),224)
                crops=[None]*3
                if meta['geometry'] is not None:
                    crops=[original_box(add_bridge_region(meta['geometry'],224)['regions'][name],t) for name in PARTS]
                    for scale,fraction in enumerate(config['patch_fractions']):
                        for patch in grid_boxes(crops,rgb.shape,config['grid_points'],fraction):
                            for operator in config['operators']:
                                altered=intervene(rgb,[patch['box']],operator,f'{sid}:{scale}:{patch["region"]}:{patch["ix"]}:{patch["iy"]}:{operator}')
                                x,_=prepare(altered,training['image_size']);inputs.append(x);specs.append(dict(patch,name='grid',scale=scale,operator=operator))
                whole=[0,0,rgb.shape[1],rgb.shape[0]]
                for patch in grid_boxes([whole],rgb.shape,config['coarse_grid_points'],config['coarse_patch_fraction']):
                    for operator in config['coarse_operators']:
                        altered=intervene(rgb,[patch['box']],operator,f'{sid}:coarse:{patch["ix"]}:{patch["iy"]}:{operator}')
                        x,_=prepare(altered,training['image_size']);inputs.append(x);specs.append(dict(patch,name='coarse',operator=operator))
                logits,boxes=predict(model,inputs,[mask]*len(inputs));scores,selected,selected_boxes,objectness=image_scores(logits,boxes)
                query=logits.softmax(-1)[...,:2].amax(-1).argmax(-1);original_query=int(query[0])
                fixed=logits[:,original_query,:2].softmax(-1)[:,1]
                margins=selected[:,1]-selected[:,0]
                if float((logits[0]-logits[1]).abs().max())>1e-6:raise ValueError('No-op changed DETR outputs')
                ious=box_iou(selected_boxes,selected_boxes[0]);sign=1 if source['label']==1 else -1
                for i,spec in enumerate(specs):
                    row=dict(source,kind='detr_resnet50',seed=training['seed'],**spec,probability=float(scores[i]),margin=float(margins[i]),correct_probability_drop=float(sign*(scores[0]-scores[i])),correct_margin_drop=float(sign*(margins[0]-margins[i])),fixed_query_probability=float(fixed[i]),fixed_query_correct_probability_drop=float(sign*(fixed[0]-fixed[i])),selected_query=int(query[i]),original_query=original_query,query_changed=bool(query[i]!=query[0]),selected_box_cxcywh=selected_boxes[i].cpu().tolist(),original_box_iou=float(ious[i]),objectness=float(objectness[i]),changed_model_channel_values=int(np.count_nonzero(inputs[i]!=base)))
                    output.write(json.dumps(row)+'\n')
                output.flush();designs.append(dict(source,crops=crops,shape=list(rgb.shape),specs=specs,local_scan_available=meta['geometry'] is not None))
                write_json(root/'design.json',dict(records=designs))
                print(f'Removal maps {len(designs)}/{len(manifest["records"])}',flush=True)
        write_json(root/'status.json',dict(state='completed',finished_at=now(),images=len(designs),training_performed=False,independent_final_test=False,nano_validation='pending'))
    except BaseException as error:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),error_type=type(error).__name__,error=str(error)));raise


if __name__=='__main__':main()
