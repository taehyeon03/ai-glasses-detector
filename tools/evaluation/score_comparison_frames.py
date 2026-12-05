"""Write the per-frame log of the model comparison plan for one model and one input set.

Plan: 모델비교_실험계획_평가기준표.pdf section 6-①. One CSV row per scored frame:
model, set, clip_id, frame_idx, t, label(0/1), score, glasses_found(0/1), reason,
t_pre_ms, t_det_ms, t_cls_ms, t_total_ms.

Input sets:
  clips:DIR                         11 validation clips (clip_manifest.csv), sampled at 5 fps
  frames:DIR:TIMES_JSON:LABEL:SET   a folder of raw Nano frames with one label, e.g. N1 ordinary glasses
  validation:VIEW_CACHE             the synthetic validation split; it is used only to choose τ at FPR 5%

Runtimes:
  nano        existing bundle with YuNet landmarks (hw/nano_runtime.py)
  yoloe-crop  existing bundle with the YOLOE glasses box (hw/yoloe_glasses_crop.py)
  daepil      YOLOE + MobileCLIP-S0 (hw/daepil_runtime.py)
  clip        a run of camera_glasses.training.clip_view_comparison (M0r, M5, M6); --bundle is the run folder
  yolo        a run of camera_glasses.training.single_stage_yolo (M4); --bundle is the run folder
  camera-parts  zero-shot camera-part pipeline (camera_glasses.inference.camera_parts); --bundle holds
              face_detection_yunet_2023mar.onnx; the score is the best part score, not a probability
  camera-part-yolo  light camera-part detector run (camera_glasses.training.camera_part_yolo); --bundle is
              the run folder, --yunet the YuNet ONNX

Timings measured on a PC are labelled with --device and are not Jetson Nano timings.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2

COLUMNS = ['model', 'set', 'clip_id', 'frame_idx', 't', 'label', 'score', 'glasses_found', 'reason',
           't_pre_ms', 't_det_ms', 't_cls_ms', 't_total_ms', 'device']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clip_frames(root):
    root = Path(root)
    for row in csv.DictReader((root / 'clip_manifest.csv').open(encoding='utf-8-sig')):
        path = root / 'clips' / row['clip']
        if sha256(path) != row['clip_sha256']:
            raise ValueError('clip hash mismatch: ' + row['clip'])
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        step, index = round(fps / 5), 0
        set_name = 'P1' if row['label'] == 'camera_glasses' else 'N0'
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if index % step == 0:
                yield set_name, row['clip'][:-4], index, index / fps, int(row['label'] == 'camera_glasses'), bgr
            index += 1
        capture.release()


def folder_frames(spec):
    folder, times, label, set_name = spec.split(':')
    times = json.loads(Path(times).read_text())
    start = min(times.values())
    for index, name in enumerate(sorted(times)):
        yield set_name, Path(folder).name, index, times[name] - start, int(label), cv2.imread(str(Path(folder) / name))


def validation_frames(view_cache):
    rows = json.loads((Path(view_cache) / 'metadata.json').read_text())['rows']
    for index, row in enumerate(r for r in rows if r['split'] == 'validation'):
        yield 'validation', row['sample_id'], index, 0., int(row['label']), cv2.imread(row['path'])


def make_runtime(args):
    if args.runtime == 'daepil':
        from hw.daepil_runtime import DaepilRuntime
        return DaepilRuntime(args.bundle)
    if args.runtime == 'clip':
        from tools.evaluation.comparison_runtimes import ClipRuntime
        return ClipRuntime(args.bundle, args.yoloe)
    if args.runtime == 'yolo':
        from tools.evaluation.comparison_runtimes import YoloRuntime
        return YoloRuntime(args.bundle)
    if args.runtime == 'camera-parts':
        from camera_glasses.inference.camera_parts import CameraPartRuntime
        return CameraPartRuntime(Path(args.bundle) / 'face_detection_yunet_2023mar.onnx')
    if args.runtime == 'camera-part-yolo':
        from camera_glasses.inference.camera_parts import CameraPartYoloRuntime
        return CameraPartYoloRuntime(args.bundle, args.yunet)
    if args.runtime == 'yoloe-crop':
        from hw.yoloe_glasses_crop import YoloeCropRuntime
        return YoloeCropRuntime(args.bundle, args.yoloe, args.calibration, providers=('cpu',), target_policy='largest_face')
    from hw.nano_runtime import NanoRuntime
    return NanoRuntime(args.bundle, providers=('cpu',), target_policy='largest_face')


def timings(result):
    """Split the runtime's timings into the plan's pre / detect / classify / total fields."""
    total = result.get('pipeline_ms')
    detect = result.get('detector_ms')
    classify = result.get('inference_ms')
    known = [v for v in (detect, classify) if v is not None]
    pre = total - sum(known) if total is not None else None
    return pre, detect, classify, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--model', required=True, help='plan ID and name, e.g. M3-dino-max-s42')
    parser.add_argument('--runtime', choices=['nano', 'yoloe-crop', 'daepil', 'clip', 'yolo', 'camera-parts', 'camera-part-yolo'], required=True)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--yoloe')
    parser.add_argument('--calibration')
    parser.add_argument('--yunet', help='YuNet ONNX for the camera-part-yolo runtime')
    parser.add_argument('--input', action='append', required=True)
    parser.add_argument('--device', required=True, help='where the timings were measured, e.g. pc-5070ti-cpu')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.repo)
    runtime = make_runtime(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        for spec in args.input:
            kind, value = spec.split(':', 1)
            frames = clip_frames(value) if kind == 'clips' else folder_frames(value) if kind == 'frames' else validation_frames(value)
            for set_name, clip_id, index, t, label, bgr in frames:
                result = runtime.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                score = result.get('camera_probability')
                found = result.get('reason') == 'scored'
                pre, detect, classify, total = timings(result)
                writer.writerow(dict(model=args.model, set=set_name, clip_id=clip_id, frame_idx=index, t=round(t, 4), label=label,
                                     score='' if score is None else score, glasses_found=int(found), reason=result.get('reason'),
                                     t_pre_ms=pre, t_det_ms=detect, t_cls_ms=classify, t_total_ms=total, device=args.device))
    runtime.close()
    print(args.model, 'done', out, flush=True)


if __name__ == '__main__':
    main()
