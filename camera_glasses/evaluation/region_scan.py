"""Score-blind grids of equal-area source interventions."""
import math

import numpy as np


def grid_boxes(crops, shape, points, fraction):
    active = [c for c in crops if c is not None]
    if not active:
        raise ValueError('No active crops')
    side = max(2, int(min(min(c[2]-c[0], c[3]-c[1]) for c in active) * fraction))
    rows = []
    for region, crop in enumerate(crops):
        if crop is None:
            continue
        left, top = math.ceil(crop[0]), math.ceil(crop[1])
        right, bottom = math.floor(crop[2]), math.floor(crop[3])
        if right-left < side or bottom-top < side:
            raise ValueError('Scan patch does not fit')
        for iy, y in enumerate(np.linspace(top, bottom-side, points)):
            for ix, x in enumerate(np.linspace(left, right-side, points)):
                x, y = int(round(x)), int(round(y))
                box = [x, y, x+side, y+side]
                if not (0 <= x < x+side <= shape[1] and 0 <= y < y+side <= shape[0]):
                    raise ValueError('Scan outside original image')
                rows.append(dict(region=region, ix=ix, iy=iy, box=box, side=side))
    return rows
