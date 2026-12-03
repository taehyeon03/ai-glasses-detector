"""Post-hoc, fixed-weight input ablation after whole-frame video failure."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from camera_glasses.data.aspect_ratio import letterbox,original_box
from camera_glasses.data.image_transforms import geometry
from camera_glasses.experiments.records import provenance,sha256,write_json
from camera_glasses.models.glasses_detr import build_model,image_scores
from camera_glasses.training.input_regions import now
from tools.evaluation.detr_evidence import prepare,predict
from tools.evaluation.score_video_windows import score_dataset


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',required=True);parser.add_argument('--config',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        torch.set_num_threads(6);cv2.setNumThreads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True);training=checkpoint['config'];model=build_model(training,False).cuda().eval();model.load_state_dict(checkpoint['model'])
        path=Path(config['video_datasets'][0]);data=json.loads(path.read_text())
        from camera_glasses.data.source_permissions import assert_dataset
        assert_dataset(data)
        detector_path=Path(training['view_cache'])/'face_detection_yunet_2023mar.onnx'
        detector=cv2.FaceDetectorYN.create(str(detector_path),'',(224,224),.6,.3,5000)
        record=provenance(config);record.update(checkpoint_sha256=sha256(args.checkpoint),dataset_sha256=sha256(path),selection_sha256=sha256(config['frontal_selection']),detector_sha256=sha256(detector_path),post_hoc_after_whole_frame_result=True,new_training=False,threshold_changed=False)
        write_json(root/'provenance.json',record);write_json(root/'config.json',config)
        predictions={str(f):[] for f in config['zoom_factors']}
        for start in range(0,len(data['frames']),32):
            frames=data['frames'][start:start+32];inputs={str(f):[] for f in config['zoom_factors']};masks={str(f):[] for f in config['zoom_factors']};pending=[]
            for frame in frames:
                image=Image.open(path.parent/frame['path']).convert('RGB');rgb=np.asarray(image)
                if hashlib.sha256(rgb.tobytes()).hexdigest()!=frame['rgb_sha256']:raise ValueError('Frame RGB changed')
                small,t=letterbox(image,224);detector.setScoreThreshold(.6);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
                if faces is None:detector.setScoreThreshold(.3);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
                info=geometry(faces[0],224) if faces is not None and len(faces)==1 else None
                box=original_box(info['roi'],t) if info is not None else None
                if box is None:
                    for factor in config['zoom_factors']:predictions[str(factor)].append(dict(frame_id=frame['frame_id'],rgb_sha256=frame['rgb_sha256'],camera_score=None,reason='geometry_missing_or_multiple_faces'))
                    continue
                pending.append(frame)
                cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
                for factor in config['zoom_factors']:
                    halfw=(box[2]-box[0])*factor/2;halfh=(box[3]-box[1])*factor/2
                    crop=image.crop((max(0,cx-halfw),max(0,cy-halfh),min(image.width,cx+halfw),min(image.height,cy+halfh)))
                    x,m=prepare(np.asarray(crop),training['image_size']);inputs[str(factor)].append(x);masks[str(factor)].append(m)
            for factor in config['zoom_factors']:
                key=str(factor)
                if not pending:continue
                logits,boxes=predict(model,inputs[key],masks[key]);scores,_,_,objectness=image_scores(logits,boxes)
                for i,frame in enumerate(pending):predictions[key].append(dict(frame_id=frame['frame_id'],rgb_sha256=frame['rgb_sha256'],camera_score=float(scores[i]),objectness=float(objectness[i]),reason='scored'))
        selection=set(json.loads(Path(config['frontal_selection']).read_text())['inspection_ids']);windows=[w for w in data['windows'] if w['inspection_id'] in selection];wanted={f for w in windows for f in w['frames']};front=dict(data,windows=windows,frames=[f for f in data['frames'] if f['frame_id'] in wanted])
        for key,rows in predictions.items():
            with (root/f'zoom-{key}-predictions.jsonl').open('w') as out:
                for r in rows:out.write(json.dumps(r)+'\n')
            write_json(root/f'zoom-{key}-frontal-report.json',score_dataset(front,[r for r in rows if r['frame_id'] in wanted]))
            write_json(root/f'zoom-{key}-all-report.json',score_dataset(data,rows))
            report=json.loads((root/f'zoom-{key}-frontal-report.json').read_text());print(json.dumps(dict(zoom=key,confusion=report['confusion_with_abstentions'],metrics=report['decided_metrics'])),flush=True)
        write_json(root/'status.json',dict(state='completed',finished_at=now(),training_performed=False,independent_final_test=False,jetson_validation='pending'))
    except BaseException as error:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),error=str(error)));raise


if __name__=='__main__':main()
