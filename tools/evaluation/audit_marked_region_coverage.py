"""Audit user-marked candidate components without declaring them verified lenses."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.matched_regions import crop_layouts,union_area
from camera_glasses.data.image_transforms import MEAN_RGB
from camera_glasses.experiments.records import write_json
from camera_glasses.training.input_regions import now


def overlap(a,b):
    if b is None:return None
    box=[max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
    return box if box[2]>box[0] and box[3]>box[1] else None


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--review-root',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.review_root);output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    metadata={row['sample_id']:row for row in json.loads((root/'metadata.json').read_text())['rows']}
    source=(root/'annotations.jsonl').read_bytes();records={}
    for line in source.decode().splitlines():
        record=json.loads(line);records[record['sample_id']]=record
    (output/'private-annotation-snapshot.jsonl').write_bytes(source)
    results=[];illustrations=[]
    for sid,annotation in records.items():
        row=metadata[sid];objects=annotation['objects']
        result=dict(sample_id=sid,case_id=row['case_id'],time=row['time'],annotation_status=annotation['status'],
                    semantics='unconfirmed marked components; not verified camera apertures',n_marked_objects=len(objects))
        if not objects or row['geometry'] is None:
            result['state']='no_boxes_or_no_geometry';results.append(result);continue
        with Image.open(row['path']) as source_image:image=source_image.convert('RGB')
        rgb=np.asarray(image)
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=row['rgb_sha256']:raise ValueError('The reviewed image changed')
        _,transform=letterbox(image,224)
        before,valid,_,layouts=crop_layouts(image,row['geometry'],transform,sid)
        marked=[];masked=rgb.copy();coverages=[]
        for obj in objects:
            x0,y0,x1,y1=obj['box']
            box=[max(0,math.floor(x0)),max(0,math.floor(y0)),min(image.width,math.ceil(x1)),min(image.height,math.ceil(y1))]
            marked.append(box);masked[box[1]:box[3],box[0]:box[2]]=MEAN_RGB
            overlap_boxes=[overlap(box,part) for part in layouts['anatomical']]
            coverages.append(union_area(overlap_boxes)/((box[2]-box[0])*(box[3]-box[1])))
        after,_,_,_=crop_layouts(Image.fromarray(masked),row['geometry'],transform,sid)
        unchanged=bool(np.array_equal(before['anatomical'],after['anatomical']))
        result.update(state='audited',coverage_per_marked_box=coverages,all_marked_components_outside=bool(max(coverages)==0),
                      fixed_local_inputs_identical_after_joint_mask=unchanged,
                      changed_local_channel_values=int(np.count_nonzero(before['anatomical']!=after['anatomical'])),
                      fixed_geometry=True,global_input_excluded_when_local_valid=bool(valid.sum()>0))
        results.append(result)
        if len(illustrations)<2:illustrations.append((row,rgb,marked,layouts['anatomical'],result))
    write_json(output/'audit.json',dict(created_at=now(),annotation_snapshot_sha256=hashlib.sha256(source).hexdigest(),
        n_saved=len(records),n_confirmed=sum(a['status']=='confirmed' for a in records.values()),
        n_audited=sum(r['state']=='audited' for r in results),
        n_all_marked_components_outside=sum(r.get('all_marked_components_outside',False) for r in results),
        n_identical_inputs_after_mask=sum(r.get('fixed_local_inputs_identical_after_joint_mask',False) for r in results),
        results=results,actual_lens_semantics_verified=False,
        scope='Input-tensor equality under frozen detector geometry. This does not assign camera versus LED identity.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for index,(row,rgb,marked,parts,result) in enumerate(illustrations):
        figure,axis=plt.subplots(figsize=(12,7))
        axis.imshow(rgb)
        for box in marked:axis.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,edgecolor='cyan',linewidth=2))
        for box in parts:
            if box is not None:axis.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,edgecolor='orange',linewidth=2))
        axis.set_title(f"{row['case_id']} / {row['time']}s: cyan=user-marked components (unverified); orange=model crops")
        axis.axis('off');figure.tight_layout();figure.savefig(output/f'coverage-{index}.png',dpi=150);plt.close(figure)


if __name__=='__main__':main()
