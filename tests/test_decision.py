import unittest

from pipeline.decision import EmaDecision, FrameVote, TemporalEMA, TemporalVote, make_decision


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def feed(vote, clock, scores, step=0.1):
    states = []
    for score in scores:
        clock.now += step
        states.append(vote.update(dict(camera_probability=score))["state"])
    return states


class FrameVoteTests(unittest.TestCase):
    def test_alert_needs_required_votes(self):
        clock = Clock()
        vote = FrameVote(window=10, required=7, clock=clock)
        states = feed(vote, clock, [0.9] * 6)
        self.assertNotIn("alert", states)
        self.assertEqual(feed(vote, clock, [0.9]), ["alert"])

    def test_ordinary_glasses_never_alert(self):
        clock = Clock()
        vote = FrameVote(clock=clock)
        self.assertNotIn("alert", feed(vote, clock, [0.1, 0.2, 0.3] * 20))

    def test_low_confidence_frames_do_not_vote(self):
        clock = Clock()
        vote = FrameVote(window=3, required=3, min_confidence=0.6, clock=clock)
        states = feed(vote, clock, [0.55, 0.45, 0.58])
        self.assertEqual(states, ["low_confidence"] * 3)
        self.assertEqual(len(vote.votes), 0)

    def test_missing_faces_reset_the_window(self):
        clock = Clock()
        vote = FrameVote(window=10, required=7, reset_after_missing=3, clock=clock)
        feed(vote, clock, [0.9] * 6)
        self.assertEqual(feed(vote, clock, [None, None, None]), ["no_score", "no_score", "reset"])
        self.assertNotIn("alert", feed(vote, clock, [0.9] * 6))

    def test_one_missing_frame_keeps_the_window(self):
        clock = Clock()
        vote = FrameVote(window=10, required=7, reset_after_missing=3, clock=clock)
        feed(vote, clock, [0.9] * 6)
        self.assertEqual(feed(vote, clock, [None, 0.9]), ["no_score", "alert"])

    def test_cooldown_limits_repeated_alerts(self):
        clock = Clock()
        vote = FrameVote(window=3, required=3, cooldown_s=5.0, clock=clock)
        states = feed(vote, clock, [0.9] * 30, step=0.5)
        alerts = [i for i, s in enumerate(states) if s == "alert"]
        self.assertEqual(alerts, [2, 12, 22])

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            FrameVote(window=5, required=6)


class EmaTests(unittest.TestCase):
    def test_matches_branch_rule(self):
        ema = TemporalEMA()
        states = [ema.update(0.9, 0.2 * i)["state"] for i in range(10)]
        self.assertEqual(states[:9], ["collecting"] * 9)
        self.assertEqual(states[9], "camera_glasses")
        self.assertEqual(ema.update(None, 2.2)["reset_reason"], "missing_prediction")

    def test_gap_resets(self):
        ema = TemporalEMA()
        for i in range(9):
            ema.update(0.9, 0.2 * i)
        self.assertEqual(ema.update(0.9, 5.0)["reset_reason"], "capture_gap")

    def test_alert_and_cooldown(self):
        clock = Clock()
        decision = EmaDecision(clock=clock)
        states = []
        for i in range(60):
            clock.now = 0.2 * i
            states.append(decision.update(dict(camera_probability=0.9, frame_received_at=0.2 * i))["state"])
        alerts = [i for i, s in enumerate(states) if s == "alert"]
        self.assertEqual(alerts[0], 9)
        self.assertEqual(alerts[1], 9 + 25)

    def test_ordinary_scores_never_alert(self):
        decision = EmaDecision()
        states = [decision.update(dict(camera_probability=0.2, frame_received_at=0.2 * i))["state"] for i in range(30)]
        self.assertNotIn("alert", states)

    def test_once_per_target_until_face_is_lost(self):
        decision = EmaDecision(once_per_target=True)
        t = [0.0]

        def step(score):
            t[0] += 0.2
            return decision.update(dict(camera_probability=score, frame_received_at=t[0]))["state"]
        states = [step(0.9) for _ in range(60)]
        self.assertEqual(states.count("alert"), 1)
        self.assertEqual(step(None), "reset")
        states = [step(0.9) for _ in range(10)]
        self.assertEqual(states.count("alert"), 1)

    def test_make_decision(self):
        self.assertIsInstance(make_decision({}), EmaDecision)
        self.assertIsInstance(make_decision({"mode": "vote"}), FrameVote)


class TemporalVoteTests(unittest.TestCase):
    def feed(self, vote, scores, step=0.2):
        return [vote.update(s, step * (i + 1)) for i, s in enumerate(scores)]

    def test_seven_of_ten(self):
        vote = TemporalVote()
        states = [r["state"] for r in self.feed(vote, [0.9] * 6 + [0.1] * 3 + [0.9])]
        self.assertEqual(states[:9], ["collecting"] * 9)
        self.assertEqual(states[9], "camera_glasses")
        vote = TemporalVote()
        self.assertEqual(self.feed(vote, [0.9] * 6 + [0.1] * 4)[-1]["state"], "ordinary_glasses")

    def test_one_outlier_does_not_flip(self):
        # A single 0.99 frame moves EMA (alpha 0.3) from 0.2 to about 0.44; the vote moves by one.
        vote = TemporalVote()
        results = self.feed(vote, [0.2] * 10 + [0.99] + [0.2] * 3)
        self.assertTrue(all(r["state"] == "ordinary_glasses" for r in results[9:]))
        self.assertEqual(results[10]["camera_votes"], 1)

    def test_missing_frame_is_skipped(self):
        vote = TemporalVote()
        results = self.feed(vote, [0.9] * 5 + [None, None] + [0.9] * 5)
        self.assertEqual(results[6]["n_frames"], 5)
        self.assertEqual(results[-1]["state"], "camera_glasses")

    def test_three_missing_frames_reset(self):
        vote = TemporalVote()
        results = self.feed(vote, [0.9] * 10 + [None] * 3)
        self.assertEqual(results[-1]["reset_reason"], "missing_prediction")
        self.assertEqual(results[-1]["n_frames"], 0)
        self.assertEqual(results[-1]["state"], "collecting")

    def test_gap_and_box_jump_reset(self):
        vote = TemporalVote()
        self.feed(vote, [0.9] * 9)
        self.assertEqual(vote.update(0.9, 5.0)["reset_reason"], "capture_gap")
        vote = TemporalVote()
        vote.update(0.9, 0.2, [0, 0, 10, 10])
        result = vote.update(0.9, 0.4, [100, 100, 110, 110])
        self.assertEqual(result["reset_reason"], "large_box_change")
        self.assertEqual(result["n_frames"], 1)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            TemporalVote(window=5, required=6)
        vote = TemporalVote()
        vote.update(0.5, 1.0)
        with self.assertRaises(ValueError):
            vote.update(0.5, 1.0)
        with self.assertRaises(ValueError):
            vote.update(float("nan"), 1.2)


if __name__ == "__main__":
    unittest.main()
