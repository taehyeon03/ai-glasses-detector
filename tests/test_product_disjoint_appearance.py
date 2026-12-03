import numpy as np

from tools.evaluation.product_disjoint_appearance import rotate_tiles


def test_tile_rotation_preserves_pixels_positions_and_internal_gradient_magnitudes():
    image = np.random.default_rng(4).integers(0, 256, (3, 112, 112), dtype=np.uint8)
    transformed = rotate_tiles(image)
    np.testing.assert_array_equal(np.sort(image.flatten()), np.sort(transformed.flatten()))
    np.testing.assert_array_equal(rotate_tiles(transformed), image)
    for y in range(4):
        for x in range(4):
            original = image[:, y*28:(y+1)*28, x*28:(x+1)*28].astype(int)
            changed = transformed[:, y*28:(y+1)*28, x*28:(x+1)*28].astype(int)
            for axis in (1, 2):
                np.testing.assert_array_equal(np.sort(np.abs(np.diff(original, axis=axis)).flatten()),
                                              np.sort(np.abs(np.diff(changed, axis=axis)).flatten()))
