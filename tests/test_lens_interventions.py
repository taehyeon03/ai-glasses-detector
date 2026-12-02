"""Check intervention locality, complete removal and control comparability."""
import numpy as np
import pytest
from PIL import Image

from camera_glasses.evaluation.lens_interventions import (
    box_mask, coverage_profile, harmonic_fill, intervene, matched_controls,
    square_box, transplant)


def test_square_contains_fractional_source_annotation():
    source = [10.9, 15.2, 22.1, 26.3]
    box = square_box(source, 13, 64, 64)
    assert box[0] <= 10 and box[1] <= 15
    assert box[2] >= 23 and box[3] >= 27
    assert box[2] - box[0] == box[3] - box[1] == 13
    with pytest.raises(ValueError):
        square_box(source, 12, 64, 64)


@pytest.mark.parametrize('mode', ['mean', 'blur', 'telea', 'harmonic_noise'])
def test_interventions_change_no_pixels_outside_registered_mask(mode):
    rgb = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    boxes = [[12, 13, 20, 21], [31, 20, 39, 28]]
    altered = intervene(rgb, boxes, mode, 'fixed')
    mask = box_mask(rgb.shape, boxes)
    assert np.array_equal(altered[~mask], rgb[~mask])
    assert np.any(altered[mask] != rgb[mask])
    assert np.array_equal(altered, intervene(rgb, boxes, mode, 'fixed'))


def test_linear_imputation_recovers_a_harmonic_plane_without_noise():
    yy, xx = np.indices((32, 32))
    image = np.stack([xx + yy + 20, xx + yy + 40, xx + yy + 60], -1).astype(np.uint8)
    mask = box_mask(image.shape, [[10, 10, 18, 18]])
    assert np.array_equal(harmonic_fill(image, mask, 'plane', noise=0), image)


def test_source_removal_reaches_every_overlapping_view():
    image = np.zeros((48, 64, 3), np.uint8)
    image[18:24, 25:31] = 255
    altered = intervene(image, [[25, 18, 31, 24]], 'mean', 'source')
    # One source feature is visible in two crops. Both must lose it.
    for crop in [[10, 10, 40, 35], [20, 12, 55, 40]]:
        before = np.asarray(Image.fromarray(image).crop(crop).resize((112, 112)))
        after = np.asarray(Image.fromarray(altered).crop(crop).resize((112, 112)))
        assert not np.array_equal(before, after)
    assert np.array_equal(transplant(image, [25, 18, 31, 24], [25, 18, 31, 24]), image)


def test_controls_match_area_and_encoder_exposure_without_erasing_candidates():
    image = np.random.default_rng(3).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    target = [20, 20, 26, 26]
    crops = [[10, 10, 70, 65], [75, 5, 95, 75], None]
    random, texture, audit = matched_controls(image, target, [target], crops, 'controls', count=3)
    assert audit['state'] == 'matched'
    assert len({tuple(b) for b in random + texture}) == 6
    for box in random + texture:
        assert (box[2] - box[0]) * (box[3] - box[1]) == 36
        assert not box_mask(image.shape, [box])[20:26, 20:26].any()
        assert np.max(abs(coverage_profile(box, crops) - coverage_profile(target, crops))) <= .1
