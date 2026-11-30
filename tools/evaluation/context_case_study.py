"""Illustrate fixed diagnostic cases without publishing faces or assigning LED identity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.matched_regions import crop_layouts
from camera_glasses.data.image_transforms import MEAN_RGB
from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.context_regions import ContextMeanLinear
from camera_glasses.experiments.records import write_json
from camera_glasses.evaluation.video import git_state

CASES=['c53c45d860d6b789108188b7','65793fa56f2e4553018d2578','8c37d548c979b949d744e707']


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--runs',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path(config['matched_video_cache'])/'review'
    raw=(root/'annotations.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=config['review_snapshot_sha256']:raise ValueError('Review snapshot changed')
    annotations={r['sample_id']:r for r in (json.loads(l) for l in raw.decode().splitlines())}
    metadata={r['sample_id']:r for r in json.loads((root/'metadata.json').read_text())['rows']}
    teacher=TeacherForInference(config).cuda().eval().requires_grad_(False)
    heads={}
    for seed in config['seeds']:
        path=Path(args.runs)/f'bridge_only-s{seed}'/'checkpoint.pt'
        head=ContextMeanLinear('bridge_only').cuda().eval().requires_grad_(False)
        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);heads[seed]=head
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    figure,axes=plt.subplots(len(CASES),2,figsize=(12,9),gridspec_kw=dict(width_ratios=[2.5,1]))
    rows=[]
    for index,sid in enumerate(CASES):
        meta=metadata[sid];annotation=annotations[sid]
        with Image.open(meta['path']) as original:image=original.convert('RGB')
        rgb=np.asarray(image)
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=meta['rgb_sha256']:raise ValueError('Image changed')
        _,transform=letterbox(image,224)
        before,valid,_,boxes=crop_layouts(image,meta['geometry'],transform,sid)
        if not valid[1]:raise ValueError('No bridge view')
        masked=rgb.copy()
        for obj in annotation['objects']:
            x0,y0,x1,y1=obj['box'];masked[max(0,math.floor(y0)):math.ceil(y1),max(0,math.floor(x0)):math.ceil(x1)]=MEAN_RGB
        after,_,_,_=crop_layouts(Image.fromarray(masked),meta['geometry'],transform,sid)
        identical=bool(np.array_equal(before['anatomical'][1],after['anatomical'][1]))
        probabilities={}
        encoded=[]
        for parts in [before['anatomical'],after['anatomical']]:
            local=teacher.encode(torch.from_numpy(parts).cuda()).reshape(1,3,16,384)
            encoded.append(torch.cat([torch.zeros((1,1,16,384),device='cuda'),local],1))
        for seed,head in heads.items():
            scores=[float(head(tokens,torch.from_numpy(valid[None]).cuda()).softmax(1)[0,1]) for tokens in encoded]
            probabilities[str(seed)]=dict(before=scores[0],after=scores[1],absolute_difference=abs(scores[0]-scores[1]))
        rows.append(dict(sample_id=sid,case_id=meta['case_id'],time=meta['time'],bridge_input_identical=identical,
                         probabilities=probabilities,actual_camera_identity='not assigned; candidate boxes retained',
                         selection='three diagnostic examples, not a representative estimate'))
        axes[index,0].imshow(rgb)
        for obj in annotation['objects']:
            x0,y0,x1,y1=obj['box'];axes[index,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='cyan',linewidth=2))
        x0,y0,x1,y1=boxes['anatomical'][1]
        axes[index,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='orange',linewidth=2))
        axes[index,0].set_title(f"{meta['case_id']} / {meta['time']}s")
        axes[index,1].imshow(before['anatomical'][1].transpose(1,2,0))
        axes[index,1].set_title(f"Bridge input; score {probabilities['42']['before']:.3f}\nUnchanged after candidate masks: {identical}")
        for axis in axes[index]:axis.axis('off')
    figure.suptitle('Cyan: user-marked candidates; orange: bridge crop. Candidate identities remain unconfirmed.')
    figure.tight_layout();figure.savefig(output/'private-bridge-inputs.png',dpi=160);plt.close(figure)
    write_json(output/'evidence.json',dict(rows=rows,no_annotations_modified=True,reference_confirmed_user_records=0,
                                        scope='Pixel equality and model scores under fixed detector geometry',**git_state()))


if __name__=='__main__':main()
