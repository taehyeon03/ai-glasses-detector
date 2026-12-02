"""Save private illustrations of class-associated patches, without lens-label claims."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from camera_glasses.data.aspect_ratio import letterbox, views
from camera_glasses.data.image_transforms import geometry
from camera_glasses.evaluation.video import resolve_video, stream_frames, parse_time
from camera_glasses.experiments.records import write_json
from tools.evaluation.explain_dino import ExplanationRuntime, influential_cell
from tools.evaluation.video_dataset import load_set


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--runs',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path(args.config).read_text())
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    runtime=ExplanationRuntime(config,args.runs,root)
    data=load_set(config['video_set'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    examples=[]
    for label in ['camera_glasses','ordinary_glasses']:
        candidates=[(case,segment) for case in data['cases'] for segment in case['segments']
                    if segment['label']==label and segment.get('view')=='frontal']
        case,segment=candidates[0]
        moment=(parse_time(segment['start'])+parse_time(segment['end']))/2
        video=resolve_video(case['url'])
        frames=list(stream_frames(video,moment,moment+1,2))
        rgb=frames[0][1]
        small,transform=letterbox(Image.fromarray(rgb),224)
        runtime.detector.setScoreThreshold(.6)
        _,faces=runtime.detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
        if faces is None:
            runtime.detector.setScoreThreshold(.3)
            _,faces=runtime.detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
        if faces is None or len(faces)!=1:
            examples.append(dict(case_id=case['id'],label=label,state='geometry_missing'))
            continue
        info=geometry(faces[0],224)
        values,box=views(Image.fromarray(rgb),info,transform,224,112,True)
        inputs={key:torch.from_numpy(value).cuda() for key,value in values.items()}
        with torch.no_grad():
            teacher_tokens=torch.cat([runtime.teacher.encode(inputs['global_image'])[:,None],
                runtime.teacher.encode(inputs['parts'].flatten(0,1)).reshape(1,3,16,384)],1)
            cnn_tokens=runtime.student.tokens(inputs['global_image'],inputs['parts'])
        figure=plt.figure(figsize=(10,7.5))
        grid=figure.add_gridspec(3,3,height_ratios=[1.1,1,1])
        axis=figure.add_subplot(grid[0,:])
        x0,y0,x1,y1=box
        axis.imshow(rgb[y0:y1,x0:x1])
        axis.axis('off')
        axis.set_title(f'{label} / {case["id"]} / {moment:.1f}s (unreviewed label)',fontsize=11)
        model_values={}
        for row,(name,head,tokens) in enumerate([('DINOv2',runtime.heads['original_dino_parts'],teacher_tokens),
                                                 ('CNN',runtime.student.head,cnn_tokens)],1):
            with torch.no_grad():
                scores=(F.normalize(head.project(tokens),dim=-1) @ F.normalize(head.prototypes[1],dim=-1).T).amax(-1)[0,1:].cpu().numpy()
                probability=head(tokens,inputs['valid']).softmax(-1)[0,1].item()
                selected,cell=influential_cell(head,tokens,inputs['valid'])
            low,high=float(scores.min()),float(scores.max())
            for part,part_name in enumerate(['Left outer','Bridge','Right outer']):
                axis=figure.add_subplot(grid[row,part])
                axis.imshow(values['parts'][0,part].transpose(1,2,0))
                heat=np.repeat(np.repeat(scores[part].reshape(4,4),28,0),28,1)
                axis.imshow(heat,cmap='magma',alpha=.5,vmin=low,vmax=max(high,low+1e-6))
                if selected==part:
                    y,x=divmod(cell,4)
                    axis.add_patch(Rectangle((x*28,y*28),28,28,fill=False,edgecolor='#00ffff',linewidth=3))
                axis.axis('off')
                axis.set_title(f'{name} / {part_name} (score {probability:.3f})',fontsize=9)
            model_values[name]=dict(camera_score=probability,selected_part=selected,selected_cell=cell,
                                   prototype_similarity=scores.tolist())
        figure.suptitle('Class-associated prototype matches; cyan = model-selected patch',fontsize=12)
        figure.text(.5,.015,'Colors are scaled within each model. These maps are not verified camera-lens locations.',ha='center',fontsize=9)
        figure.tight_layout(rect=[0,.03,1,.95])
        file=root/f'{label}-prototype-map.png'
        figure.savefig(file,dpi=160)
        plt.close(figure)
        examples.append(dict(case_id=case['id'],label=label,time=moment,models=model_values,file=file.name,
                             label_status='pending human review',camera_lens_annotations=False))
    write_json(root/'examples.json',dict(selection='first frontal segment of each class in the fixed manifest; illustration only',
                                        private_images=True,examples=examples))


if __name__=='__main__':main()
