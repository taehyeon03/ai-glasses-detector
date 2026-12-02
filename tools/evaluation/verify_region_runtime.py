"""Verify original classifier logits before interpreting shared-encoder experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from camera_glasses.models.part_prototypes import TeacherForInference, EvidenceStudent
from camera_glasses.experiments.records import sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--bundles', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    metadata = json.loads((Path(config['view_cache'])/'metadata.json').read_text())
    indices = [i for i,row in enumerate(metadata['rows']) if row['split']=='validation'][:5]
    arrays = {key:np.load(Path(folder)/file, mmap_mode='r') for key,folder,file in [
        ('global_image',config['view_cache'],'roi_crop.npy'),
        ('full_image',config['view_cache'],'full.npy'),
        ('parts',config['part_cache'],'parts.npy'),
        ('valid',config['part_cache'],'valid.npy'),
        ('quality',config['part_cache'],'quality.npy')]}
    result = dict(passed=True, scope='FP32 original models and shared-encoder path; five validation inputs',
                  script_sha256=sha256(__file__), models={})
    for name,source,bundle in [('dino',config['source_teacher_run'],'pilot-dinov2_frozen_mil-s42'),
                               ('cnn',config['source_cnn_run'],'pilot-imagenet_frozen_mil-s42')]:
        saved = torch.load(Path(source)/'checkpoint.pt', map_location='cpu', weights_only=True)
        network = TeacherForInference(config) if name=='dino' else EvidenceStudent(pretrained=False)
        (network.head if name=='dino' else network).load_state_dict(saved['model'])
        network = network.cuda().eval()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(Path(args.bundles)/bundle/'model.onnx'), sess_options=options,
                                       providers=['CPUExecutionProvider'])
        cases = []
        for index in indices:
            values = {key:np.array(array[index:index+1], copy=True) for key,array in arrays.items()}
            inputs = {key:torch.from_numpy(array).cuda() for key,array in values.items()}
            with torch.no_grad():
                expected = network(inputs['global_image'],inputs['parts'],inputs['quality'],inputs['valid']).cpu().numpy()
                if name=='dino':
                    # The video runtime batches the whole photo and the glasses crop together.
                    encoded = network.encode(torch.cat([inputs['full_image'],inputs['global_image']]))
                    local = network.encode(inputs['parts'].flatten(0,1)).reshape(1,3,16,384)
                    shared = network.head(torch.cat([encoded[1:2,None],local],1),inputs['valid']).cpu().numpy()
                else:
                    shared = network.head(network.tokens(inputs['global_image'],inputs['parts']),inputs['valid']).cpu().numpy()
            actual = session.run(None,{item.name:values[item.name] for item in session.get_inputs()})[0]
            cases.append(dict(validation_index=index, onnx_max_abs_error=float(np.max(np.abs(expected-actual))),
                              shared_encoder_max_abs_error=float(np.max(np.abs(expected-shared))),
                              same_decision=bool(expected.argmax(1)[0]==actual.argmax(1)[0])))
        passed = all(case['onnx_max_abs_error']<.002 and case['shared_encoder_max_abs_error']<.002 and case['same_decision'] for case in cases)
        result['passed'] &= passed
        result['models'][name] = dict(passed=passed, cases=cases, checkpoint_sha256=sha256(Path(source)/'checkpoint.pt'))
        del network
        torch.cuda.empty_cache()
    write_json(args.output,result)
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise ValueError('Reference model parity failed')


if __name__=='__main__':
    main()
