"""Source-pixel interventions whose geometry does not depend on model scores."""
import hashlib
import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def generator(key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little'))


def square_box(box, side, width, height):
    if side < 1 or side > min(width, height):
        raise ValueError('Invalid intervention size')
    left, top, right, bottom = math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])
    if side < max(right - left, bottom - top):
        raise ValueError('Square would truncate a marked candidate')
    x = int(np.clip(round((box[0] + box[2] - side) / 2), max(0, right - side), min(left, width - side)))
    y = int(np.clip(round((box[1] + box[3] - side) / 2), max(0, bottom - side), min(top, height - side)))
    return [x, y, x + side, y + side]


def box_mask(shape, boxes):
    mask = np.zeros(shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
            raise ValueError('Intervention is outside the source')
        mask[y0:y1, x0:x1] = True
    return mask


def overlap_area(a, b):
    if b is None:
        return 0.
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def coverage_profile(box, crops):
    area = (box[2] - box[0]) * (box[3] - box[1])
    return np.array([overlap_area(box, crop) / area for crop in crops])


def descriptor(image, box):
    x0, y0, x1, y1 = box
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    return np.array([gray.mean() / 255, gray.std() / 128,
                     np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()) / 10])


def matched_controls(image, target, excluded, crops, key, count=5, tolerance=.10):
    """Match source area and exposure to each active encoder crop first."""
    side = target[2] - target[0]
    actual_profile = coverage_profile(target, crops)
    available = [b for b in crops if b is not None]
    if not available:
        raise ValueError('No encoder crops')
    bounds = [max(0, math.floor(min(b[0] for b in available))),
              max(0, math.floor(min(b[1] for b in available))),
              min(image.shape[1], math.ceil(max(b[2] for b in available))),
              min(image.shape[0], math.ceil(max(b[3] for b in available)))]
    # Outside-input targets are still audited, without fabricating a control effect.
    if not actual_profile.any():
        return [], [], dict(target_profile=actual_profile.tolist(), state='outside_active_inputs')
    if bounds[2] - bounds[0] < side or bounds[3] - bounds[1] < side:
        raise ValueError('Intervention exceeds crop envelope')
    rng = generator(key)
    pool, seen = [], set()
    for _ in range(16000):
        x = int(rng.integers(bounds[0], bounds[2] - side + 1))
        y = int(rng.integers(bounds[1], bounds[3] - side + 1))
        box = [x, y, x + side, y + side]
        if (x, y) in seen or any(overlap_area(box, b) > 0 for b in excluded):
            continue
        seen.add((x, y))
        if np.max(np.abs(coverage_profile(box, crops) - actual_profile)) > tolerance:
            continue
        pool.append(box)
        if len(pool) >= 128:
            break
    if len(pool) < count * 2:
        raise ValueError('Insufficient area-and-crop-coverage matched controls')
    desc = np.stack([descriptor(image, box) for box in pool])
    distance = np.linalg.norm((desc - descriptor(image, target)) / np.maximum(desc.std(0), .05), axis=1)
    random_ids = rng.choice(len(pool), count, replace=False).tolist()
    texture_ids = [int(i) for i in np.argsort(distance) if int(i) not in random_ids][:count]
    return [pool[i] for i in random_ids], [pool[i] for i in texture_ids], dict(
        state='matched', target_profile=actual_profile.tolist(), n_pool=len(pool),
        coverage_tolerance=tolerance, source_area=side * side)


def harmonic_fill(image, mask, key, noise=.01):
    """Eight-neighbor linear imputation with noise, following ROAD's principle.

    This independent RGB implementation uses quantization and is not an exact
    reproduction of ROAD's normalized floating-point preprocessing.
    Reference: https://arxiv.org/abs/2202.00449
    """
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        return image.copy()
    lookup = {tuple(p): i for i, p in enumerate(coordinates)}
    rows, cols, weights = [], [], []
    rhs = np.zeros((len(coordinates), 3), np.float64)
    for i, (y, x) in enumerate(coordinates):
        diagonal = 0.
        for dy, dx in [(a, b) for a in [-1, 0, 1] for b in [-1, 0, 1] if a or b]:
            ny, nx = int(y + dy), int(x + dx)
            if not (0 <= ny < image.shape[0] and 0 <= nx < image.shape[1]):
                continue
            weight = 1 / 12 if dy and dx else 1 / 6
            diagonal += weight
            if mask[ny, nx]:
                rows.append(i); cols.append(lookup[ny, nx]); weights.append(-weight)
            else:
                rhs[i] += weight * image[ny, nx] / 255.
        rows.append(i); cols.append(i); weights.append(diagonal)
    matrix = coo_matrix((weights, (rows, cols)), shape=(len(coordinates), len(coordinates))).tocsr()
    values = spsolve(matrix, rhs) + generator(key).normal(0, noise, rhs.shape)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite imputation')
    result = image.copy()
    result[mask] = np.clip(np.rint(values * 255), 0, 255).astype(np.uint8)
    return result


def intervene(image, boxes, mode, key):
    mask = box_mask(image.shape, boxes)
    result = image.copy()
    if mode == 'harmonic_noise':
        return harmonic_fill(image, mask, key)
    if mode == 'telea':
        return cv2.inpaint(image, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    if mode == 'mean':
        result[mask] = [123, 116, 103]
    elif mode == 'blur':
        result[mask] = cv2.GaussianBlur(image, (0, 0), 5)[mask]
    else:
        raise ValueError('Unknown intervention')
    return result


def transplant(image, destination, source):
    result = image.copy()
    x0, y0, x1, y1 = destination
    sx0, sy0, sx1, sy1 = source
    patch = cv2.resize(image[sy0:sy1, sx0:sx1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    result[y0:y1, x0:x1] = patch
    return result
