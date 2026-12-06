import unittest
from types import SimpleNamespace

import numpy as np

from hw.comparison_onnx_runtimes import SingleStageYoloRuntime
from pipeline.decision import TemporalVote


class FakeYoloSession:
    def __init__(self, scores=(.1, .8)):
        self.scores = scores

    def get_inputs(self):
        return [SimpleNamespace(name="image")]

    def run(self, names, feed):
        return [np.array([320, 320, 200, 100, *self.scores], dtype=np.float32).reshape(1, 6, 1)]


class TestM4LiveBoxes(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.model = SingleStageYoloRuntime.__new__(SingleStageYoloRuntime)
        self.model.size = 640
        self.model.require_box = True
        self.model.session = FakeYoloSession()

    def test_box_coordinates_exclude_letterbox_padding(self):
        r = self.model.predict(self.frame)
        self.assertEqual(r["estimated_glasses_box"], [220., 190., 420., 290.])
        self.assertGreater(r["camera_probability"], .5)

    def test_restarts_after_three_missing_boxes(self):
        policy = TemporalVote()
        hit = self.model.predict(self.frame)
        for i in range(10):
            state = policy.update(hit["camera_probability"], i / 5, hit["estimated_glasses_box"])
        self.assertEqual(state["state"], "camera_glasses")
        self.model.session = FakeYoloSession((.08, .12))
        miss = self.model.predict(self.frame)
        self.assertIsNone(miss["camera_probability"])
        self.assertIsNone(miss["estimated_glasses_box"])
        for i in range(10, 13):
            state = policy.update(miss["camera_probability"], i / 5)
        self.assertEqual(state["state"], "collecting")
        self.assertEqual(state["n_frames"], 0)
        self.assertEqual(state["reset_reason"], "missing_prediction")
        state = policy.update(hit["camera_probability"], 13 / 5, hit["estimated_glasses_box"])
        self.assertEqual(state["n_frames"], 1)

    def test_benchmark_mode_keeps_scores_for_weak_anchors(self):
        self.model.require_box = False
        self.model.session = FakeYoloSession((.08, .12))
        r = self.model.predict(self.frame)
        self.assertEqual(r["reason"], "low_confidence_box")
        self.assertAlmostEqual(r["camera_probability"], .6)
        self.assertNotIn("estimated_glasses_box", r)
