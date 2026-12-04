"""Export a CLIP comparison run (M0r, M5, M6) to an ONNX bundle that the Jetson Nano can run without PyTorch.

The run comes from camera_glasses.training.clip_view_comparison.
The bundle holds:
  classifier.onnx       image pixels (1, 3, S, S) -> logits for [ordinary_glasses, camera_glasses]
                        The text embeddings of the prompts and the logit scale are folded into the graph.
  yoloe-26n-seg.onnx    the same YOLOE glasses detector that the PC runtime used (yoloe_crop view only)
  bundle.json           preprocessing, hashes and the parity check against PyTorch
hw/clip_crop_runtime.py reads this bundle on the Nano.
Opset 13 keeps the graph loadable by ONNX Runtime 1.10 and TensorRT 8.2 on JetPack 4.6.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Classifier(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        from camera_glasses.training.clip_view_comparison import projected
        self.kind, self.model, self.projected = encoder.kind, encoder.model, projected
        self.register_buffer('text', encoder.text.float().cpu())
        self.register_buffer('scale', encoder.scale.float().cpu())

    def forward(self, pixels):
        if self.kind == 'mobileclip_s0':
            features = self.model.encode_image(pixels, normalize=True)
        else:
            features = F.normalize(self.projected(self.model.get_image_features(pixel_values=pixels)), dim=-1)
        return self.scale * (features.float() @ self.text.T)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, help='clip_view_comparison run folder with config.json and checkpoint.pt')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import onnx
    import onnxruntime as ort
    from camera_glasses.training.clip_view_comparison import Encoder, PADDING
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((run / 'config.json').read_text())
    encoder = Encoder(config)
    checkpoint = run / 'checkpoint.pt'
    if config.get('train', True):
        encoder.trainable.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['trainable'])
    if encoder.kind != 'mobileclip_s0' and hasattr(encoder.model, 'set_attn_implementation'):
        encoder.model.set_attn_implementation('eager')  # plain MatMul/Softmax attention for opset 13
    model = Classifier(encoder).cpu().float().eval()
    size = 256 if encoder.kind == 'mobileclip_s0' else 224
    rng = np.random.default_rng(0)
    samples = torch.from_numpy(rng.random((4, 3, size, size), dtype=np.float32))
    if encoder.kind != 'mobileclip_s0':
        samples = (samples - torch.tensor(CLIP_MEAN)[:, None, None]) / torch.tensor(CLIP_STD)[:, None, None]
    path = out / 'classifier.onnx'
    with torch.no_grad():
        torch.onnx.export(model, samples[:1], str(path), input_names=['pixels'], output_names=['logits'],
                          opset_version=13, do_constant_folding=True, dynamo=False)
        reference = model(samples).numpy()
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    exported = np.concatenate([session.run(None, {'pixels': samples[i:i+1].numpy()})[0] for i in range(len(samples))])
    softmax = lambda x: np.exp(x - x.max(1, keepdims=True)) / np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)
    parity = dict(samples=len(samples), max_abs_logit_difference=float(np.abs(exported - reference).max()),
                  max_abs_probability_difference=float(np.abs(softmax(exported)[:, 1] - softmax(reference)[:, 1]).max()))
    # Random inputs are far from real crops and the logit scale is 100, so fp32 reordering shows up.
    # MobileCLIP-S0 differed by 1.1e-3 on 2026-12-04; real frames are checked against the PC logs on the Nano.
    if parity['max_abs_probability_difference'] > 5e-3:
        raise ValueError(f'ONNX output differs from PyTorch: {parity}')
    if config['view'] == 'yoloe_crop':
        shutil.copy2(config['yoloe_onnx'], out / 'yoloe-26n-seg.onnx')
    preprocess = (dict(resize='shortest_edge', size=256, interpolation='bilinear', crop=256, mean=None, std=None)
                  if encoder.kind == 'mobileclip_s0' else
                  dict(resize='shortest_edge', size=224, interpolation='bicubic', crop=224, mean=CLIP_MEAN, std=CLIP_STD))
    bundle = dict(source_run=str(run), experiment_id=config.get('experiment_id'), encoder=encoder.kind, view=config['view'],
                  checkpoint_sha256=digest(checkpoint) if config.get('train', True) else None,
                  classifier_sha256=digest(path),
                  detector_sha256=digest(out / 'yoloe-26n-seg.onnx') if config['view'] == 'yoloe_crop' else None,
                  crop_padding=PADDING, detector_threshold=.15, preprocess=preprocess, class_order=['ordinary_glasses', 'camera_glasses'],
                  opset=13, parity_with_pytorch=parity, torch_version=torch.__version__, onnxruntime_version=ort.__version__)
    (out / 'bundle.json').write_text(json.dumps(bundle, indent=2) + '\n')
    print(json.dumps(bundle, indent=2))


if __name__ == '__main__':
    main()
