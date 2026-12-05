import unittest

from camera_glasses.evaluation.temporal_policies import Policy, aggregate, replay
from camera_glasses.evaluation.temporal_decision import TemporalEMA


def rows(scores):
    return [dict(seconds=i/5, score=p) for i, p in enumerate(scores)]


class TemporalPolicyTests(unittest.TestCase):
    def test_two_stage_needs_four_distinct_positive_frames(self):
        self.assertFalse(replay(rows([.9]*3), 'two_stage_guarded')['warning'])
        self.assertAlmostEqual(replay(rows([.9]*10), 'two_stage_guarded')['first_warning'], .6)

    def test_one_spike_causes_single_frame_false_alarm_but_not_confirmation(self):
        stream = rows([.1]*4+[.99]+[.1]*5)
        self.assertTrue(replay(stream, 'single_frame')['warning'])
        for policy in ['ema_10', 'mean_10', 'vote_6_of_10', 'two_stage_guarded']:
            self.assertFalse(replay(stream, policy)['warning'])

    def test_missing_prediction_resets_all_confirmation_evidence(self):
        stream = rows([.9, .9, None, .9, .9])
        self.assertFalse(replay(stream, 'two_stage_guarded')['warning'])
        self.assertTrue(replay(rows([.9]*10), 'ema_10', 'missing_middle_one')['abstained'])

    def test_alarm_that_was_already_sent_is_not_erased_by_missing_frame(self):
        result = replay(rows([.9]*4+[None]), 'two_stage_guarded')
        self.assertTrue(result['warning'])
        self.assertFalse(result['abstained'])

    def test_all_missing_does_not_mean_confident_ordinary(self):
        result = replay(rows([None]*10), 'ema_10')
        self.assertTrue(result['abstained'])
        result.update(label='camera_glasses')
        other = dict(result, label='ordinary_glasses')
        metric = aggregate([result, other])
        self.assertEqual(metric['camera_recall_including_abstentions'], 0)
        self.assertEqual(metric['coverage'], 0)

    def test_gap_and_subject_change_cannot_complete_two_stage_warning(self):
        for gap, box in [(1.0, [0, 0, 10, 10]), (.4, [100, 100, 110, 110])]:
            rule = Policy('two_stage_guarded')
            rule.update(.9, 0, [0, 0, 10, 10])
            rule.update(.9, .2, [0, 0, 10, 10])
            rule.update(.9, gap, box)
            rule.update(.9, gap+.2, box)
            self.assertIsNone(rule.first_warning)

    def test_duplicate_timestamp_cannot_count_twice(self):
        rule = Policy('two_stage_guarded')
        rule.update(.9, 0)
        with self.assertRaises(ValueError):
            rule.update(.9, 0)

    def test_ema_matches_existing_implementation(self):
        stream = rows([.1, .9, .2, .8, .3, .7, .4, .6, .5, .95])
        expected = TemporalEMA()
        for row in stream:
            last = expected.update(row['score'], row['seconds'])
        actual = replay(stream, 'ema_10')
        self.assertEqual(actual['score_at_deadline'], last['ema_score'])
        self.assertEqual(actual['warning'], last['state'] == 'camera_glasses')


if __name__ == '__main__':
    unittest.main()
