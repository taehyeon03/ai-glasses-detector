import unittest

import numpy as np

from hw.yunet import decode, nms


def empty(size):
    outputs = {}
    for stride in (8, 16, 32):
        n = (size // stride) ** 2
        outputs["cls_%d" % stride] = np.zeros((1, n, 1), np.float32)
        outputs["obj_%d" % stride] = np.zeros((1, n, 1), np.float32)
        outputs["bbox_%d" % stride] = np.zeros((1, n, 4), np.float32)
        outputs["kps_%d" % stride] = np.zeros((1, n, 10), np.float32)
    return outputs


class YuNetDecodeTests(unittest.TestCase):
    def test_no_face_returns_none(self):
        self.assertIsNone(decode(empty(224), 224, 224, 0.6))

    def test_single_anchor_is_decoded_like_opencv(self):
        out = empty(224)
        cols = 224 // 16
        index = 3 * cols + 5  # row 3, column 5
        out["cls_16"][0, index, 0] = 0.81
        out["obj_16"][0, index, 0] = 1.0
        out["bbox_16"][0, index] = [0.5, 0.5, np.log(4), np.log(2)]
        out["kps_16"][0, index] = [0.25, 0.75] * 5
        faces = decode(out, 224, 224, 0.6)
        self.assertEqual(faces.shape, (1, 15))
        x, y, w, h = faces[0, :4]
        self.assertAlmostEqual(w, 64, places=3)
        self.assertAlmostEqual(h, 32, places=3)
        self.assertAlmostEqual(x, (5.5 * 16) - 32, places=3)
        self.assertAlmostEqual(y, (3.5 * 16) - 16, places=3)
        self.assertAlmostEqual(faces[0, 4], 5.25 * 16, places=3)
        self.assertAlmostEqual(faces[0, 5], 3.75 * 16, places=3)
        self.assertAlmostEqual(faces[0, -1], 0.9, places=5)

    def test_nms_removes_overlaps(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]], np.float32)
        scores = np.array([0.9, 0.8, 0.7], np.float32)
        self.assertEqual(nms(boxes, scores, 0.3, 10), [0, 2])


if __name__ == "__main__":
    unittest.main()
