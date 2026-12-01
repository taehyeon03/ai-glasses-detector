"""Paired perturbations within one input view, with video as the sampling unit."""
import hashlib

import cv2
import numpy as np

from camera_glasses.data.image_transforms import MEAN_RGB


def control_cells(key, selected, count=10, seed=20261130):
    if not 0 <= selected < 16 or not 1 <= count <= 15:
        raise ValueError('Expected a 4 by 4 grid and distinct control cells')
    digest = hashlib.sha256(f'{seed}:{key}'.encode()).digest()
    generator = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    candidates = [index for index in range(16) if index != selected]
    return generator.choice(candidates, size=count, replace=False).tolist()


def alter_patch(image, cell, replacement):
    """Change one grid cell of a CHW uint8 input, leaving all other pixels intact."""
    if image.shape != (3, 112, 112) or image.dtype != np.uint8 or not 0 <= cell < 16:
        raise ValueError('Expected a 112 by 112 RGB input and a valid grid cell')
    y, x = divmod(cell, 4)
    ys, xs = slice(y*28, (y+1)*28), slice(x*28, (x+1)*28)
    result = image.copy()
    if replacement == 'mean':
        result[:, ys, xs] = MEAN_RGB[:, None, None]
    elif replacement == 'blur':
        blurred = cv2.GaussianBlur(image.transpose(1, 2, 0), (15, 15), 0).transpose(2, 0, 1)
        result[:, ys, xs] = blurred[:, ys, xs]
    else:
        raise ValueError('Unknown replacement')
    return result


def clustered_effect(rows, key, repeats=1000, seed=20261130):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['case_id'], []).append(row[key])
    values = np.array([np.mean(items) for items in grouped.values()], dtype=float)
    if not len(values):
        return dict(n_videos=0, n_frames=0, mean=None, interval95=None)
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(repeats, len(values)), replace=True).mean(1)
    return dict(n_videos=len(values), n_frames=len(rows), mean=float(values.mean()),
                interval95=np.quantile(samples, [.025, .975]).tolist(),
                unit='unweighted mean of per-video effects; bootstrap videos, not frames')
