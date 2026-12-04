"""Reproduce 대필's two training augmentations for the landmark-based models.

대필's YOLOE + MobileCLIP model was trained with two augmentations:
- Crop jitter: the crop center moves by up to ±5% of the crop side, and the crop side is scaled to 92–120%.
- Horizontal motion blur with probability 0.5. The kernel length is 0.8–2.5% of the crop width, odd and at least 3.

On the live Nano recording, its scores stayed stable while the crop moved from frame to frame.
Our models were trained on one fixed crop per image without blur. These functions apply the same
two changes to our inputs, so the augmentation is the only difference in the retraining comparison.

For the landmark-based models, the jitter moves and scales the YuNet eye points around the ROI center.
The existing geometry code then rebuilds every region from the moved points. All views of a sample
therefore shift together, like a detector error.
"""
import cv2
import numpy as np

from camera_glasses.data.image_transforms import geometry as landmark_geometry

SHIFT = .05
SCALE = (.92, 1.20)
BLUR_PROBABILITY = .5
BLUR_FRACTION = (.008, .025)


def draw(rng):
    """Draw one jitter and one blur decision that every view of a sample shares."""
    return dict(dx=rng.uniform(-SHIFT, SHIFT), dy=rng.uniform(-SHIFT, SHIFT), scale=rng.uniform(*SCALE),
                blur=rng.random() < BLUR_PROBABILITY, blur_fraction=rng.uniform(*BLUR_FRACTION))


def jitter_box(box, sample):
    """Move and scale a box [x0, y0, x1, y1] about its center."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2 + sample['dx'] * w, (y0 + y1) / 2 + sample['dy'] * h
    w, h = w * sample['scale'], h * sample['scale']
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def jitter_geometry(info, sample, size=224):
    """Rebuild YuNet-based regions after moving and scaling the landmarks about the ROI center."""
    if info is None:
        return None
    x0, y0, x1, y1 = info['roi']
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    shift = np.array([sample['dx'] * (x1 - x0), sample['dy'] * (y1 - y0)])
    points = center + sample['scale'] * (np.asarray(info['landmarks'], dtype=float) - center) + shift
    fx, fy, fw, fh = info['face_box']
    face_center = center + sample['scale'] * (np.array([fx + fw / 2, fy + fh / 2]) - center) + shift
    fw, fh = fw * sample['scale'], fh * sample['scale']
    face = [face_center[0] - fw / 2, face_center[1] - fh / 2, fw, fh, *points.reshape(-1), info['confidence']]
    return landmark_geometry(face, size)


def blur_length(width, sample):
    length = int(round(sample['blur_fraction'] * width))
    length = max(3, length)
    return length if length % 2 else length + 1


def motion_blur(rgb, sample, reference_width=None):
    """Apply horizontal motion blur to an HxWx3 uint8 view when the sample draws it."""
    if not sample['blur']:
        return rgb
    length = blur_length(reference_width or rgb.shape[1], sample)
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1 / length
    return cv2.filter2D(rgb, -1, kernel, borderType=cv2.BORDER_REFLECT)
