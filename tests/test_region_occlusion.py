import unittest
import numpy as np
from camera_glasses.evaluation.region_occlusion import alter_patch, control_cells, clustered_effect


class RegionOcclusionTests(unittest.TestCase):
    def test_controls_are_repeatable_distinct_and_exclude_the_selected_cell(self):
        selected = 7
        first = control_cells('video:segment:time', selected)
        self.assertEqual(first, control_cells('video:segment:time', selected))
        self.assertEqual(len(set(first)), 10)
        self.assertNotIn(selected, first)

    def test_perturbations_change_only_the_requested_area(self):
        image = np.random.default_rng(42).integers(0, 256, (3, 112, 112), dtype=np.uint8)
        allowed = np.zeros((112, 112), dtype=bool)
        allowed[28:56, 56:84] = True
        for replacement in ['mean', 'blur']:
            result = alter_patch(image, 6, replacement)
            np.testing.assert_array_equal(result[:, ~allowed], image[:, ~allowed])
            self.assertGreater(np.count_nonzero(result[:, allowed] != image[:, allowed]), 0)
        np.testing.assert_array_equal(image, image.copy())

    def test_longer_videos_do_not_gain_weight_from_more_frames(self):
        short = [dict(case_id='a', effect=0), dict(case_id='b', effect=1)]
        long = [short[0]]*100 + short[1:]
        a = clustered_effect(short, 'effect')
        b = clustered_effect(long, 'effect')
        self.assertEqual(a['mean'], .5)
        self.assertEqual(a['mean'], b['mean'])
        self.assertEqual(a['interval95'], b['interval95'])


if __name__ == '__main__':
    unittest.main()
