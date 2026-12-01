"""Map square detector coordinates back through an aspect-preserving resize.

Copied from camera_glasses/data/aspect_ratio.py (experiments/* branches) so the Nano
runtime on main uses the same letterbox geometry as the video evaluations.
"""
import cv2
import numpy as np
from PIL import Image

from pipeline.image_views import BILINEAR, MEAN_RGB, PARTS, add_bridge_region


def letterbox(image, size):
    scale = min(size / image.width, size / image.height)
    width = max(1, min(size, round(image.width * scale)))
    height = max(1, min(size, round(image.height * scale)))
    left, top = (size - width) // 2, (size - height) // 2
    canvas = Image.new("RGB", (size, size), tuple(MEAN_RGB.tolist()))
    canvas.paste(image.resize((width, height), BILINEAR), (left, top))
    return np.asarray(canvas), dict(left=left, top=top, scale_x=width/image.width,
                                    scale_y=height/image.height, width=image.width, height=image.height)


def original_box(box, transform):
    x0, y0, x1, y1 = box
    tx, ty = transform["left"], transform["top"]
    sx, sy = transform["scale_x"], transform["scale_y"]
    width, height = transform["width"], transform["height"]
    mapped = [max(0., min(width, (x0-tx)/sx)), max(0., min(height, (y0-ty)/sy)),
              max(0., min(width, (x1-tx)/sx)), max(0., min(height, (y1-ty)/sy))]
    return mapped if mapped[2] > mapped[0] and mapped[3] > mapped[1] else None


def views(image, info, transform, size, local_size, need_parts):
    # Construct every region before mapping. Recomputing distances after an
    # anisotropic coordinate normalization would recreate the original error.
    roi = original_box(info["roi"], transform)
    if roi is None:
        return None, None
    crop = np.asarray(image.crop(tuple(roi)).resize((size,size), BILINEAR))
    values = dict(global_image=crop.transpose(2,0,1)[None].copy())
    if need_parts:
        regions = add_bridge_region(info, size)["regions"]
        parts = np.zeros((3,3,local_size,local_size), dtype=np.uint8)
        quality = np.zeros((3,4), dtype=np.float32)
        valid = np.zeros(3, dtype=np.float32)
        for index, name in enumerate(PARTS):
            box = original_box(regions[name], transform)
            if box is None:
                continue
            patch = np.asarray(image.crop(tuple(box)).resize((local_size,local_size),BILINEAR))
            gray = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
            parts[index] = patch.transpose(2,0,1)
            quality[index] = [min(np.log1p(cv2.Laplacian(gray,cv2.CV_64F).var())/10,1),
                              gray.mean()/255,gray.std()/128,info["confidence"]]
            valid[index] = 1
        values.update(parts=parts[None],quality=quality[None],valid=valid[None])
    return values, [int(round(v)) for v in roi]
