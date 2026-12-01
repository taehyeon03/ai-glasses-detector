import unittest

from pipeline.decision import FrameVote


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


if __name__ == "__main__":
    unittest.main()
