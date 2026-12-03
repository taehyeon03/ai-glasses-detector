import unittest

from pipeline.two_stage_warning import TwoStageWarning


def events(scores):
    warning = TwoStageWarning()
    changes = []
    for index, score in enumerate(scores):
        event = warning.update(score, index / 2)
        if event is not None:
            changes.append((event.state, event.seconds))
    return changes


class TwoStageWarningTest(unittest.TestCase):
    def test_two_isolated_errors_expire_without_warning(self):
        self.assertEqual(events([.6, .6, None, .1, .1, .1]),
                         [("suspected", .5), ("clear", 2.5)])

    def test_confirmation_requires_new_frames(self):
        self.assertEqual(events([.5, .6, .6, .6, .8]),
                         [("suspected", .5), ("warning", 1.5)])

    def test_confirmation_can_restart_after_timeout(self):
        scores = [.8, .1, .8, .1, .1, .8, .1, .8, .8, .8, .8]
        self.assertEqual(events(scores),
                         [("suspected", 1.0), ("clear", 3.0), ("suspected", 4.0), ("warning", 5.0)])

    def test_duplicate_time_cannot_count_twice(self):
        warning = TwoStageWarning()
        self.assertIsNone(warning.update(.7, 0))
        with self.assertRaises(ValueError):
            warning.update(.7, 0)
        self.assertEqual(warning.update(.7, .5).state, "suspected")


if __name__ == "__main__":
    unittest.main()
