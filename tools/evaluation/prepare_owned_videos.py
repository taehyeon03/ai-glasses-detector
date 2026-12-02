"""Bind previously exported own-video frames to verified permitted originals."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.image_transforms import geometry
from camera_glasses.data.source_permissions import assert_source,assert_dataset,REGISTRY
from camera_glasses.experiments.records import sha256,write_json
from tools.evaluation.export_video_windows import load_local_sources


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',action='append',required=True);parser.add_argument('--sources',action='append',required=True);parser.add_argument('--case-set',action='append',required=True);parser.add_argument('--selection',required=True);parser.add_argument('--output',required=True);parser.add_argument('--detector',required=True);args=parser.parse_args()
    cases={}
    for entry in args.case_set:
        for case in json.loads(Path(entry).read_text())['cases']:
            if case['review']['status']!='confirmed':raise ValueError('Own-video class label is not confirmed')
            classes={s['label'] for s in case['segments']}
            if len(classes)!=1 or not classes<={'camera_glasses','ordinary_glasses'}:raise ValueError('Time-aligned reviewed labels required')
            cases[case['id']]=dict(case,label=next(iter(classes)))
    sources={}
    for path in args.sources:sources.update(load_local_sources(path))
    selected=set(json.loads(Path(args.selection).read_text())['inspection_ids']);windows=[];frames=[];locations={};labels={};verified={}
    for entry in args.dataset:
        path=Path(entry);data=json.loads(path.read_text());by_id={f['frame_id']:f for f in data['frames']}
        for window in data['windows']:
            if window['inspection_id'] not in selected:continue
            case=window['case_id']
            if case not in sources:raise ValueError('Missing locally held original: '+case)
            digest=sha256(sources[case]['path']);assert_source(dict(case_id=case,source_sha256=digest))
            if case not in cases or digest!=cases[case]['source_sha256']:raise ValueError('Confirmed class manifest does not match the original')
            verified[case]=digest;window=dict(window,label=cases[case]['label'],source_sha256=digest,label_basis='User-confirmed case manifest; source export may predate confirmation');windows.append(window)
            for key in window['frames']:
                frame=dict(by_id[key]);locations[key]=path.parent/frame['path'];labels[key]=window;frames.append(frame)
    if not windows:raise ValueError('No permitted selected windows')
    if len({f['frame_id'] for f in frames})!=len(frames):raise ValueError('Duplicate selected frames')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False);(root/'frames').mkdir();(root/'review').mkdir()
    for frame in frames:
        original=locations[frame['frame_id']]
        rgb=np.asarray(Image.open(original).convert('RGB'))
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=frame['rgb_sha256']:raise ValueError('Previously exported RGB changed')
        relative='frames/'+frame['frame_id']+'.png';shutil.copy2(original,root/relative);frame['path']=relative
    dataset=dict(schema_version=1,fps=5,window_seconds=2,required_frames=10,windows=windows,frames=frames,label_status='User-confirmed class labels on own supplied videos; existing frontal development selection',permission_registry_sha256=sha256(REGISTRY),verified_original_sha256=verified)
    assert_dataset(dataset);write_json(root/'dataset.json',dataset)
    write_json(root/'selection.json',dict(inspection_ids=[w['inspection_id'] for w in windows],label_status=dataset['label_status'],excluded_unavailable_selection_ids=sorted(selected-{w['inspection_id'] for w in windows})))
    detector=cv2.FaceDetectorYN.create(args.detector,'',(224,224),.6,.3,5000);metadata=[];records=[]
    frame_lookup={f['frame_id']:f for f in frames}
    for index,window in enumerate(windows):
        frame=frame_lookup[window['frames'][len(window['frames'])//2]];image=Image.open(root/frame['path']).convert('RGB');rgb=np.asarray(image);small,_=letterbox(image,224)
        detector.setScoreThreshold(.6);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
        if faces is None:detector.setScoreThreshold(.3);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
        info=geometry(faces[0],224) if faces is not None and len(faces)==1 else None
        sid=frame['frame_id'];path=root/'review'/(sid+'.png');shutil.copy2(root/frame['path'],path)
        label={'ordinary_glasses':0,'camera_glasses':1}[window['label']]
        record=dict(sample_id=sid,case_id=window['case_id'],source_video_sha256=window['source_sha256'],time=frame['media_time'],label=label,rgb_sha256=frame['rgb_sha256'],view='frontal_or_nearfrontal')
        records.append(record);metadata.append(dict(record,path=str(path.resolve()),geometry=info))
    write_json(root/'review/metadata.json',dict(rows=metadata))
    write_json(root/'scan-manifest.json',dict(role='development_only',selection_policy='One midpoint frame per previously reviewed frontal window; no new model scores used',metadata_sha256=sha256(root/'review/metadata.json'),records=records))
    write_json(root/'preparation.json',dict(verified_original_sha256=verified,permission_registry_sha256=sha256(REGISTRY),source_dataset_sha256={p:sha256(p) for p in args.dataset},confirmed_case_manifest_sha256={p:sha256(p) for p in args.case_set},source_selection_sha256=sha256(args.selection),windows=len(windows),frames=len(frames),map_images=len(records),source_permissions_checked=True))
    print(json.dumps(dict(windows=len(windows),frames=len(frames),map_images=len(records),classes=sorted({r['label'] for r in records}))))


if __name__=='__main__':main()
