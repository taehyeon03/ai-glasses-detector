"""Export the exact selected DINO and DETR checkpoints for on-device comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import onnx
import onnxruntime as ort
import torch

from camera_glasses.models.part_prototypes import TeacherForInference
from camera_glasses.models.glasses_detr import build_model, normalized
from camera_glasses.models.stable_region_heads import create_head


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


class Detr(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, global_image, pixel_mask):
        result = self.model(pixel_values=normalized(global_image), pixel_mask=pixel_mask)
        return result.logits, result.pred_boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['dino', 'detr'], required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--head-kind', default='max_prototype',
                        help='DINO pooling head; the deployed comparator uses max_prototype')
    parser.add_argument('--detector-source', help='folder with face_detection_yunet_2023mar.onnx when the view cache has none '
                        '(YOLOE-geometry caches); the bundle still needs YuNet for the YuNet runtime')
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    save(root/'status.json', dict(state='running', kind=args.kind))
    if digest(args.checkpoint) != args.expected_sha256:
        raise ValueError('Checkpoint does not match selected evaluation')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = state['config']
    if args.kind == 'dino':
        model = TeacherForInference(config).eval()
        if args.head_kind != 'max_prototype':
            model.head = create_head(args.head_kind)
        model.head.load_state_dict(state['model'])
        metadata = json.loads((Path(config['view_cache'])/'metadata.json').read_text())
        indices = [i for i,row in enumerate(metadata['rows']) if row['split']=='validation'][:5]
        arrays = dict(global_image=np.load(Path(config['view_cache'])/'roi_crop.npy', mmap_mode='r'),
                      parts=np.load(Path(config['part_cache'])/'parts.npy', mmap_mode='r'),
                      quality=np.load(Path(config['part_cache'])/'quality.npy', mmap_mode='r'),
                      valid=np.load(Path(config['part_cache'])/'valid.npy', mmap_mode='r'))
        names = ['global_image', 'parts', 'quality', 'valid']
        out_names = ['logits']
        kind = 'dino-max' if args.head_kind == 'max_prototype' else 'dino-' + args.head_kind.replace('_', '-')
        size, local = 224, 112
        encoder_path = Path(config['teacher_dir'])/'model.safetensors'
        encoder_sha = digest(encoder_path)
        if encoder_sha != 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1':
            raise ValueError('DINO encoder differs from the selected evaluation')
    else:
        detector = build_model(config, pretrained=False)
        detector.load_state_dict(state['model'])
        detector.config._attn_implementation = 'eager'
        model = Detr(detector).eval()
        metadata = json.loads((Path(config['view_cache'])/'metadata.json').read_text())
        indices = [i for i,row in enumerate(metadata['rows']) if row['split']=='validation'][:5]
        arrays = dict(global_image=np.load(Path(config['prepared_cache'])/'pixels.npy', mmap_mode='r'),
                      pixel_mask=np.load(Path(config['prepared_cache'])/'masks.npy', mmap_mode='r'))
        names = ['global_image', 'pixel_mask']
        out_names = ['logits', 'boxes']
        kind, size, local, encoder_sha = 'detr-wide-roi', 320, 112, None
    model = model.cuda().eval().requires_grad_(False)

    def values(index):
        result = {name: np.array(array[index:index+1], copy=True) for name,array in arrays.items()}
        for name in ('global_image', 'parts'):
            if name in result:
                result[name] = result[name].astype(np.float32)
        if 'pixel_mask' in result:
            result['pixel_mask'] = result['pixel_mask'].astype(np.int64)
        return result

    sample = values(indices[0])
    torch.onnx.export(model, tuple(torch.from_numpy(sample[name]).cuda() for name in names),
                      str(root/'model.onnx'), input_names=names, output_names=out_names,
                      opset_version=13, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(str(root/'model.onnx'))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(root/'model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    used = [item.name for item in session.get_inputs()]
    checks = []
    for index in indices:
        inputs = values(index)
        with torch.no_grad():
            expected = model(*(torch.from_numpy(inputs[name]).cuda() for name in names))
        expected = [expected] if isinstance(expected, torch.Tensor) else list(expected)
        actual = session.run(None, {name:inputs[name] for name in used})
        errors = [float(np.abs(a.detach().cpu().numpy()-b).max()) for a,b in zip(expected,actual)]
        checks.append(dict(validation_index=index, max_abs_errors=errors))
    if any(max(row['max_abs_errors']) > .005 for row in checks):
        save(root/'parity.json', dict(passed=False, cases=checks))
        raise ValueError('ONNX parity tolerance exceeded')
    detector_path = Path(args.detector_source or config['view_cache'])/'face_detection_yunet_2023mar.onnx'
    shutil.copy2(detector_path, root/detector_path.name)
    save(root/'manifest.json', dict(format_version=1, mode=kind, image_size=size, detector_size=224,
          local_size=local, threshold=.5, class_order=['ordinary_glasses','camera_glasses'],
          model_sha256=digest(root/'model.onnx'), source_checkpoint_sha256=args.expected_sha256,
          encoder_sha256=encoder_sha, input_names=used, opset=13, batch_size=1,
          normalization='inside ONNX graph', roi_expansion=2. if args.kind=='detr' else 1.,
          head_kind=args.head_kind if args.kind=='dino' else None,
          display_name=('태현 · DINOv2 최대값' if args.head_kind=='max_prototype' else f'태현 · DINOv2 {args.head_kind}') if args.kind=='dino' else '태현 · DETR 넓은 안경 영역',
          crop_source='yoloe' if 'yoloe' in config['view_cache'] else 'yunet', source_run_config=config.get('experiment_id'),
          jetson_validation='pending', model_selection='existing frontal development result; not a SOTA claim'))
    save(root/'parity.json', dict(passed=True, cases=checks, scope='PC FP32; five validation inputs',
                                pixel_mask_preserved=True, global_and_local_branches_preserved=True))
    save(root/'status.json', dict(state='completed', kind=args.kind, jetson_validation='pending'))
    print(json.dumps(dict(bundle=str(root), input_names=used, parity=checks)))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if '--out' in sys.argv:
            root = Path(sys.argv[sys.argv.index('--out')+1])
            if root.is_dir():
                save(root/'status.json', dict(state='failed', error=traceback.format_exc()))
        raise
