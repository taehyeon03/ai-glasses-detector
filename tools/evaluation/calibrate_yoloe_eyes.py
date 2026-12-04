"""Fit the ratios that convert a YOLOE glasses box to the YuNet eye points, on the training split only.

The fitted ratios are used by hw/yoloe_glasses_crop.py. Validation, test, clips and live frames are
not used here, so the crop rule is fixed before any evaluation.
Usage: python -m tools.evaluation.calibrate_yoloe_eyes --view-cache DIR --yoloe ONNX --out JSON [--n 800]
"""
import argparse
import ast
import json
import random
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view-cache', required=True)
    parser.add_argument('--yoloe', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--n', type=int, default=800)
    parser.add_argument('--seed', type=int, default=20261203)
    args = parser.parse_args()
    import onnxruntime as ort
    from hw.yoloe_glasses_crop import detect_glasses
    metadata = json.loads((Path(args.view_cache)/'metadata.json').read_text())
    size = metadata['size']
    rows = [row for row in metadata['rows'] if row['split'] == 'train' and row['geometry'] not in (None, 'None', '')]
    random.Random(args.seed).shuffle(rows)
    session = ort.InferenceSession(args.yoloe, providers=['CPUExecutionProvider'])
    samples, misses = [], 0
    for row in rows[:args.n]:
        bgr = cv2.imread(row['path'])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        geometry = ast.literal_eval(row['geometry']) if isinstance(row['geometry'], str) else row['geometry']
        # The view cache stores landmarks in a stretched size x size frame.
        eyes = np.asarray(sorted(geometry['landmarks'][:2], key=lambda p: p[0]), dtype=float) * [width/size, height/size]
        box, confidence = detect_glasses(session, rgb)
        if box is None:
            misses += 1
            continue
        x0, y0, x1, y1 = box
        bw, bh = x1-x0, y1-y0
        center = eyes.mean(0)
        samples.append([np.linalg.norm(eyes[1]-eyes[0])/bw, (center[0]-(x0+x1)/2)/bw, (center[1]-(y0+y1)/2)/bh])
    samples = np.asarray(samples)
    median = np.median(samples, 0)
    result = dict(distance_per_box_width=float(median[0]), eye_center_x_offset_per_box_width=float(median[1]),
                  eye_center_y_offset_per_box_height=float(median[2]),
                  iqr=[[float(v) for v in np.percentile(samples[:, i], [25, 75])] for i in range(3)],
                  n_fitted=int(len(samples)), n_yoloe_missing=misses, split='train', seed=args.seed,
                  yoloe_path=args.yoloe, landmark_source='YuNet geometry stored in the view cache (automatic, not human-verified)')
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
