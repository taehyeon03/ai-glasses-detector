"""Cache shared video features privately and prepare a blinded human review queue."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import subprocess
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from camera_glasses.data.matched_regions import crop_layouts,LAYOUTS
from camera_glasses.data.aspect_ratio import letterbox,views
from camera_glasses.data.image_transforms import geometry
from camera_glasses.evaluation.video import resolve_video,stream_frames,parse_time,git_state
from camera_glasses.experiments.records import sha256,write_json
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.training.input_regions import now
from camera_glasses.training.region_controls import identity
from tools.evaluation.video_dataset import load_set


def review_points(case):
    binary=[(i,s) for i,s in enumerate(case['segments']) if s['label'] in {'ordinary_glasses','camera_glasses'}]
    if not binary:return []
    if len(binary)==1:
        index,segment=binary[0];start,end=map(parse_time,[segment['start'],segment['end']])
        return [(index,start+(end-start)*fraction) for fraction in [.25,.75]]
    return [(i,(parse_time(s['start'])+parse_time(s['end']))/2) for i,s in [binary[0],binary[-1]]]


def write_review(root,rows,cases):
    review=root/'review';review.mkdir(exist_ok=True)
    metadata=dict(rows=rows,source='video development set; human labels pending',model_predictions_shown=False)
    write_json(review/'metadata.json',metadata)
    write_json(review/'selection.json',dict(indices=list(range(len(rows))),sample_ids=[row['sample_id'] for row in rows],
                split='validation',metadata_sha256=sha256(review/'metadata.json')))
    with (review/'products.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['product_id','product_name']);writer.writeheader()
        for case in cases:
            writer.writerow(dict(product_id=case['id'],product_name=f"{case['product']} | {case['title']} | {case['url']}"))


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(config['matched_video_cache'])
    root.mkdir(parents=True,exist_ok=args.resume);(root/'cases').mkdir(exist_ok=True);(root/'review').mkdir(exist_ok=True)
    cv2.setNumThreads(2);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    ident=dict(source_identity=identity(config),set_sha256=sha256(config['video_set']),fps=2.0,layouts=LAYOUTS,
               geometry_policy='letterbox',selection='two fixed times per case, independent of model scores',
               cache_script_sha256=sha256(__file__))
    if (root/'config.json').exists():
        if json.loads((root/'config.json').read_text())['identity']!=ident:raise ValueError('Cache identity changed')
    else:write_json(root/'config.json',dict(identity=ident,command=sys.argv,**git_state()))
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        data=load_set(config['video_set']);encoder=TeacherForInference(config).cuda().eval().requires_grad_(False)
        detector=cv2.FaceDetectorYN.create(str(Path(config['view_cache'])/'face_detection_yunet_2023mar.onnx'),'',(224,224),.6,.3,5000)
        reviews=[];completed=[]
        for case in data['cases']:
            destination=root/'cases'/case['id']
            if (destination/'metadata.json').exists():
                saved=json.loads((destination/'metadata.json').read_text());completed.append(case['id']);reviews.extend(saved['review_rows']);continue
            if destination.exists():
                destination.rename(destination.with_name(destination.name+'-failed-'+now().replace(':','')))
            destination.mkdir();video=resolve_video(case['url']);frames=[];local_features=[];global_features=[];pixels=[];validity=[]
            selected=review_points(case);case_reviews=[];reviewed=set();fallbacks=Counter();pixel_checks=0
            write_json(root/'progress.json',dict(completed=len(completed),current_case=case['id']))
            print(f"Cache {len(completed)+1}/{len(data['cases'])}: {case['id']}",flush=True)
            for index,segment in enumerate(case['segments']):
                start,end=map(parse_time,[segment['start'],segment['end']])
                for timestamp,rgb in stream_frames(video,start,end,data['defaults']['fps']):
                    frame_key=f"{case['id']}:{index}:{timestamp}"
                    row=dict(case_id=case['id'],segment_index=index,t=timestamp,label=segment['label'],
                             rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),reason='geometry_missing')
                    image=Image.fromarray(rgb);small,transform=letterbox(image,224)
                    detector.setScoreThreshold(.6);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
                    if faces is None:
                        detector.setScoreThreshold(.3);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
                    info=geometry(faces[0],224) if faces is not None and len(faces)==1 else None
                    if faces is not None and len(faces)>1:row['reason']='multiple_faces'
                    prepared,roi=views(image,info,transform,224,112,True) if info is not None else (None,None)
                    if prepared is None:
                        valid=np.zeros(3,np.float32);parts=np.zeros((3,3,112,112),np.uint8)
                        local=np.zeros((len(LAYOUTS),3,16,384),np.float32);global_value=np.zeros((16,384),np.float32)
                    else:
                        layouts,valid,audit,boxes=crop_layouts(image,info,transform,frame_key)
                        if not np.array_equal(layouts['anatomical'],prepared['parts'][0]):raise ValueError('Video reference pixels changed')
                        pixel_checks+=1;fallbacks.update(audit['fallbacks']);parts=layouts['anatomical']
                        stacked=np.stack([layouts[name] for name in LAYOUTS])
                        local=encoder.encode(torch.from_numpy(stacked.reshape(-1,3,112,112)).cuda()).reshape(len(LAYOUTS),3,16,384).cpu().numpy()
                        global_value=encoder.encode(torch.from_numpy(prepared['global_image']).cuda())[0].cpu().numpy()
                        row.update(reason='scored',roi=roi,boxes=boxes,unique_areas=audit['unique_areas'])
                    for review_index,(segment_index,moment) in enumerate(selected):
                        if segment_index==index and review_index not in reviewed and timestamp>=moment:
                            sample_id=hashlib.sha256((frame_key+row['rgb_sha256']).encode()).hexdigest()[:24]
                            path=root/'review'/f'{sample_id}.png'
                            if not path.exists():image.save(path)
                            case_reviews.append(dict(sample_id=sample_id,product_id=case['id'],split='validation',path=str(path),
                                label=int(segment['label']=='camera_glasses'),source_url=case['url']+'&t='+str(int(timestamp)),
                                time=timestamp,case_id=case['id'],segment_index=index,geometry=info,rgb_sha256=row['rgb_sha256']))
                            reviewed.add(review_index)
                    frames.append(row);local_features.append(local);global_features.append(global_value);pixels.append(parts);validity.append(valid)
            if not frames:raise ValueError('No decoded frames')
            for name,array in [('local',local_features),('global',global_features),('semantic_pixels',pixels),('valid',validity)]:
                np.save(destination/f'{name}.npy',np.stack(array))
            saved=dict(case_id=case['id'],frames=frames,review_rows=case_reviews,reference_pixel_checks=pixel_checks,
                       fallback_counts=dict(fallbacks),case=case,video={k:v for k,v in video.items() if k not in {'stream_url','http_headers'}},
                       files={name:sha256(destination/f'{name}.npy') for name in ['local','global','semantic_pixels','valid']})
            write_json(destination/'metadata.json',saved)
            reviews.extend(case_reviews);completed.append(case['id']);write_review(root,reviews,data['cases'])
            write_json(root/'progress.json',dict(completed=len(completed),current_case=case['id']))
        write_review(root,reviews,data['cases'])
        write_json(root/'status.json',dict(state='completed',finished_at=now(),n_videos=len(completed),n_review_frames=len(reviews)))
    except BaseException:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
