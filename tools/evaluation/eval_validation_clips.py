"""Score the 11 team validation clips with deployment bundles (YuNet + crop + ONNX) and the Nano EMA rule.

Usage: python eval_clips11.py --repo REPO --clips CLIPDIR --bundle NAME=PATH [...] --out OUT
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path

import cv2
import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames_5fps(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = round(fps / 5)
    index = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if index % step == 0:
            yield index, index / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        index += 1
    cap.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--clips', required=True)
    p.add_argument('--bundle', action='append', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--yoloe', help='YOLOE glasses ONNX; replaces YuNet landmarks for the crop')
    p.add_argument('--calibration', help='train-split ratios from tools.evaluation.calibrate_yoloe_eyes')
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from hw.nano_runtime import NanoRuntime
    from pipeline.decision import TemporalEMA

    clips = Path(a.clips)
    manifest = list(csv.DictReader((clips / 'clip_manifest.csv').open(encoding='utf-8-sig')))
    for row in manifest:
        if sha256(clips / 'clips' / row['clip']) != row['clip_sha256']:
            raise ValueError('clip hash mismatch: ' + row['clip'])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for spec in a.bundle:
        name, path = spec.split('=', 1)
        if a.yoloe:
            from hw.yoloe_glasses_crop import YoloeCropRuntime
            runtime = YoloeCropRuntime(path, a.yoloe, a.calibration, providers=('cpu',), target_policy='largest_face')
        else:
            runtime = NanoRuntime(path, providers=('cpu',), target_policy='largest_face')
        info = dict(runtime.info)
        rows, clip_results = [], []
        for row in manifest:
            ema = TemporalEMA()
            states, scores, last = [], [], None
            for index, t, rgb in frames_5fps(clips / 'clips' / row['clip']):
                r = runtime.predict(rgb)
                score = r.get('camera_probability')
                d = ema.update(score, t, r.get('estimated_glasses_box') if score is not None else None)
                states.append(d['state'])
                if score is not None:
                    scores.append(score)
                last = d
                rows.append(dict(clip=row['clip'], label=row['label'], frame_index=index, t=round(t, 3),
                                 camera_score=score, reason=r['reason'], yoloe_box=r.get('yoloe_box'), ema=d['ema_score'], state=d['state'],
                                 inference_ms=r.get('inference_ms'), pipeline_ms=r.get('pipeline_ms')))
            final = last['state'] if last else 'abstain'
            decided = [s for s in states if s in ('camera_glasses', 'ordinary_glasses')]
            clip_results.append(dict(clip=row['clip'], label=row['label'], final_state=final,
                                     final_ema=last['ema_score'] if last else None,
                                     n_frames=len(states), n_scored=len(scores),
                                     mean_score=float(np.mean(scores)) if scores else None,
                                     frames_camera_ge_05=int(sum(s >= .5 for s in scores)),
                                     any_camera_decision='camera_glasses' in decided,
                                     first_decision=decided[0] if decided else None))
        with (out / f'{name}.frames.jsonl').open('w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        decided = [c for c in clip_results if c['final_state'] in ('camera_glasses', 'ordinary_glasses')]
        tp = sum(c['label'] == 'camera_glasses' and c['final_state'] == 'camera_glasses' for c in decided)
        fn = sum(c['label'] == 'camera_glasses' and c['final_state'] == 'ordinary_glasses' for c in decided)
        fp = sum(c['label'] == 'ordinary_glasses' and c['final_state'] == 'camera_glasses' for c in decided)
        tn = sum(c['label'] == 'ordinary_glasses' and c['final_state'] == 'ordinary_glasses' for c in decided)
        def f1(p, r, q):
            return 2 * p / (2 * p + r + q) if p else 0.
        macro = (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2 if decided else None
        inf = [r['inference_ms'] for r in rows if r['inference_ms'] is not None]
        summary[name] = dict(bundle=path, model_sha256=info.get('model_sha256'), providers=info.get('providers_used'),
                             confusion=dict(TN=tn, FP=fp, FN=fn, TP=tp),
                             abstained=len(clip_results) - len(decided), macro_f1_decided=macro,
                             camera_recall_all=tp / 4, ordinary_false_alarm=fp / 7,
                             cpu_inference_ms_median=float(np.median(inf)) if inf else None,
                             clips=clip_results)
        runtime.close()
        print(name, json.dumps(summary[name]['confusion']), 'abstain', summary[name]['abstained'], flush=True)
    (out / 'summary.json').write_text(json.dumps(dict(
        rule='5 fps sampling of each 3 s clip; Nano TemporalEMA (alpha 0.3, 2 s window, 10 frames, threshold 0.5); clip decision = state at last frame',
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), models=summary), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
