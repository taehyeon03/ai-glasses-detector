"""Infer frozen DINOv2 heads on private exported frames without using their labels."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from camera_glasses.data.aspect_ratio import letterbox,views
from camera_glasses.data.image_transforms import geometry
from camera_glasses.models.part_prototypes import TeacherForInference,PartMIL
from camera_glasses.models.stable_region_heads import MeanLinear
from camera_glasses.experiments.records import write_json,sha256
from camera_glasses.evaluation.video import git_state


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);parser.add_argument('--config',required=True)
    parser.add_argument('--prototype-checkpoint',required=True);parser.add_argument('--linear-checkpoint',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());source=Path(args.dataset)
    data=json.loads(source.read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    from camera_glasses.data.source_permissions import assert_dataset
    assert_dataset(data)
    write_json(root/'status.json',dict(state='running'))
    torch.set_num_threads(4);cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    teacher=TeacherForInference(config).cuda().eval().requires_grad_(False)
    detector_path=Path(config['view_cache'])/'face_detection_yunet_2023mar.onnx'
    detector=cv2.FaceDetectorYN.create(str(detector_path),'',(224,224),.6,.3,5000)
    models={}
    for name,head,path in [('dino-max-s42',PartMIL(384),args.prototype_checkpoint),('dino-mean-s42',MeanLinear(),args.linear_checkpoint)]:
        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        models[name]=head.cuda().eval().requires_grad_(False)
        write_json(root/f'{name}.metadata.json',dict(state='running',dataset_sha256=sha256(source),model_sha256=sha256(path),
            encoder_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),detector_sha256=sha256(detector_path),
            model_name=name,geometry_policy='letterbox',labels_used_for_inference=False,**git_state(),
            timing_scope='GPU compute on predecoded image; not capture-to-display latency',torch=torch.__version__,device=torch.cuda.get_device_name()))
    handles={name:(root/f'{name}.jsonl').open('x') for name in models}
    try:
        for index,row in enumerate(data['frames']):
            with Image.open(source.parent/row['path']) as original:image=original.convert('RGB')
            rgb=np.asarray(image)
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=row['rgb_sha256']:raise ValueError('Input frame hash changed')
            torch.cuda.synchronize();start=time.perf_counter()
            small,transform=letterbox(image,224)
            detector.setScoreThreshold(.6);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
            if faces is None:
                detector.setScoreThreshold(.3);_,faces=detector.detect(cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
            info=geometry(faces[0],224) if faces is not None and len(faces)==1 else None
            prepared,box=views(image,info,transform,224,112,True) if info is not None else (None,None)
            reason='multiple_faces' if faces is not None and len(faces)>1 else 'geometry_missing'
            scores={name:None for name in models}
            if prepared is not None:
                reason='scored'
                global_tokens=teacher.encode(torch.from_numpy(prepared['global_image']).cuda())[:,None]
                local=teacher.encode(torch.from_numpy(prepared['parts'].reshape(3,3,112,112)).cuda()).reshape(1,3,16,384)
                tokens=torch.cat([global_tokens,local],1);valid=torch.from_numpy(prepared['valid']).cuda()
                scores={name:float(head(tokens,valid).softmax(1)[0,1]) for name,head in models.items()}
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            for name,score in scores.items():
                handles[name].write(json.dumps(dict(frame_id=row['frame_id'],rgb_sha256=row['rgb_sha256'],camera_score=score,
                    reason=reason,estimated_glasses_box=box,inference_ms=elapsed))+'\n')
            if index%50==0:print(f'Frozen inference {index+1}/{len(data["frames"])}',flush=True)
        for name in models:
            path=root/f'{name}.metadata.json';metadata=json.loads(path.read_text())
            write_json(path,dict(metadata,state='completed',n_frames=len(data['frames'])))
        write_json(root/'status.json',dict(state='completed',n_frames=len(data['frames'])))
    except BaseException as error:
        write_json(root/'status.json',dict(state='failed',error_type=type(error).__name__));raise
    finally:
        for handle in handles.values():handle.close()


if __name__=='__main__':main()
