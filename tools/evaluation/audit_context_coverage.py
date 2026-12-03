"""Measure candidate coverage without editing the user's component identities."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from camera_glasses.data.aspect_ratio import letterbox,original_box
from camera_glasses.data.matched_regions import matched_boxes,union_area
from camera_glasses.data.image_transforms import MEAN_RGB
from camera_glasses.experiments.records import write_json
from tools.evaluation.audit_marked_region_coverage import overlap


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text())
    review=Path(config['matched_video_cache'])/'review'
    source=(review/'annotations.jsonl').read_bytes()
    if hashlib.sha256(source).hexdigest()!=config['review_snapshot_sha256']:raise ValueError('Review snapshot changed')
    annotations={r['sample_id']:r for r in (json.loads(l) for l in source.decode().splitlines())}
    metadata={r['sample_id']:r for r in json.loads((review/'metadata.json').read_text())['rows']}
    rows=[]
    for sid,annotation in annotations.items():
        meta=metadata[sid]
        if annotation['visibility']!='visible' or not annotation['objects'] or meta['geometry'] is None:continue
        with Image.open(meta['path']) as image:
            if hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()!=meta['rgb_sha256']:raise ValueError('Image changed')
            _,transform=letterbox(image,224)
            old,audit=matched_boxes(meta['geometry'],transform,sid)
            wide=original_box(meta['geometry']['roi'],transform)
            wide=list(map(round,wide)) if wide else None
            policies=dict(local_all=old['anatomical'],context_only=[wide],
                          context_edges=[wide,old['anatomical'][0],old['anatomical'][2]],
                          bridge_only=[old['anatomical'][1]],context_all=[wide]+old['anatomical'])
            masked=np.asarray(image.convert('RGB')).copy()
            fractions={name:[] for name in policies}
            for obj in annotation['objects']:
                b=obj['box'];box=[max(0,math.floor(b[0])),max(0,math.floor(b[1])),min(image.width,math.ceil(b[2])),min(image.height,math.ceil(b[3]))]
                area=(box[2]-box[0])*(box[3]-box[1])
                if area<=0:raise ValueError('Invalid candidate box')
                masked[box[1]:box[3],box[0]:box[2]]=MEAN_RGB
                for name,boxes in policies.items():
                    fractions[name].append(union_area([overlap(box,b) for b in boxes])/area)
            bridge=old['anatomical'][1]
            unchanged=None
            if bridge is not None:
                before=np.asarray(image.convert('RGB').crop(bridge).resize((112,112),Image.Resampling.BILINEAR))
                after=np.asarray(Image.fromarray(masked).crop(bridge).resize((112,112),Image.Resampling.BILINEAR))
                unchanged=bool(np.array_equal(before,after))
        rows.append(dict(bridge_input_identical_after_joint_mask=unchanged,sample_id=sid,case_id=meta['case_id'],time=meta['time'],candidate_coverage=fractions,
                         annotation_status=annotation['status']))
    summary={}
    for policy in ['local_all','context_only','context_edges','bridge_only','context_all']:
        values=[f for row in rows for f in row['candidate_coverage'][policy]]
        summary[policy]=dict(n_frames=len(rows),n_candidates=len(values),mean_fraction=float(np.mean(values)),
                             n_fully_included=sum(v>=.95 for v in values),n_outside=sum(v==0 for v in values),
                             n_frames_all_candidates_outside=sum(max(r['candidate_coverage'][policy])==0 for r in rows))
    write_json(args.output,dict(annotation_snapshot_sha256=config['review_snapshot_sha256'],summary=summary,n_bridge_inputs_identical_after_mask=sum(r['bridge_input_identical_after_joint_mask'] is True for r in rows),rows=rows,
                               semantics='unconfirmed component candidates, not verified camera apertures',
                               no_user_annotations_modified=True))


if __name__=='__main__':main()
