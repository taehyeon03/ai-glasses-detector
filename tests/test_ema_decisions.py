import tempfile
import unittest
from pathlib import Path
from camera_glasses.evaluation.temporal_decision import TemporalEMA
from camera_glasses.evaluation.ema_inspection import EMARecorder


class EMATests(unittest.TestCase):
    def test_formula_and_bounded_history(self):
        ema=TemporalEMA(alpha=.3,required_frames=2)
        self.assertEqual(ema.update(0.,0)['state'],'collecting')
        self.assertAlmostEqual(ema.update(1.,.2)['ema_score'],.3)
        self.assertAlmostEqual(ema.update(1.,.4)['ema_score'],1.)

    def test_invalid_and_target_change_reset(self):
        ema=TemporalEMA(required_frames=2)
        ema.update(.9,0,[0,0,10,10])
        state=ema.update(.9,.2,[100,100,110,110])
        self.assertEqual(state['reset_reason'],'large_box_change')
        self.assertEqual(state['n_frames'],1)
        self.assertIsNone(ema.update(None,.4)['ema_score'])
        with self.assertRaises(ValueError):ema.update(float('nan'),.5)

    def test_gap_requires_fresh_evidence(self):
        ema=TemporalEMA(required_frames=2)
        ema.update(.9,0);state=ema.update(.9,1.)
        self.assertEqual(state['state'],'collecting')
        self.assertEqual(state['reset_reason'],'capture_gap')

    def test_ten_timely_frames_finish_before_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            r=EMARecorder(Path(directory),dict(threshold=.5,model_sha256='fixture'))
            r.start('camera_glasses','screen_recapture','fixture',0)
            for i in range(10):r.observe(dict(camera_probability=.9,frame_received_at=i*.2,inference_completed_at=i*.2+.01),i*.2+.02)
            self.assertIsNone(r.active)
            self.assertEqual(r.last_result['decision'],'camera_glasses')
            self.assertLess(r.last_result['reported_after_start'],2)

    def test_late_tenth_frame_is_an_abstention_and_a_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            r=EMARecorder(Path(directory),dict(threshold=.5,model_sha256='fixture'))
            r.start('camera_glasses','screen_recapture','fixture',0)
            for i in range(9):r.observe(dict(camera_probability=.9,frame_received_at=i*.2,inference_completed_at=i*.2+.01),i*.2+.02)
            r.observe(dict(camera_probability=.9,frame_received_at=1.8,inference_completed_at=2.1),2.12)
            self.assertEqual(r.last_result['decision'],'abstain')
            self.assertEqual(r.flush()['screen_recapture']['deadline_camera_recall'],0)

    def test_no_frames_still_produces_a_failed_inspection(self):
        with tempfile.TemporaryDirectory() as directory:
            r=EMARecorder(Path(directory),dict(threshold=.5,model_sha256='fixture'))
            r.start('ordinary_glasses','real_worn','fixture',0)
            self.assertEqual(r.finish(2.01)['decision'],'abstain')
