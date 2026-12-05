"""Replay alarm rules on an identical, bounded, single-target score stream."""
from collections import deque
import math
from statistics import median

from camera_glasses.evaluation.temporal_decision import TemporalEMA
from camera_glasses.experiments.records import metrics
from pipeline.two_stage_warning import TwoStageWarning


class Policy:
    def __init__(self, name, threshold=.5, alpha=.3):
        if name not in ('single_frame', 'mean_10', 'ema_10', 'vote_6_of_10',
                        'vote_7_of_10', 'vote_9_of_10', 'two_stage_guarded'):
            raise ValueError('Unknown policy')
        self.name, self.threshold, self.alpha = name, threshold, alpha
        self.last_time = None
        self.last_box = None
        self.first_warning = None
        self.reset()

    def reset(self):
        self.history = deque()
        self.ema = TemporalEMA(threshold=self.threshold, alpha=self.alpha)
        self.two = TwoStageWarning(self.threshold)
        self.ready = False
        self.score = None
        self.last_box = None

    def update(self, score, timestamp, box=None):
        if not math.isfinite(timestamp) or timestamp < 0 or (self.last_time is not None and timestamp <= self.last_time):
            raise ValueError('Timestamps must be finite, nonnegative, and strictly increasing')
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError('Invalid score')
        discontinuity = self.last_time is not None and timestamp-self.last_time > .6
        discontinuity |= box is not None and self.last_box is not None and TemporalEMA.overlap(box, self.last_box) < .2
        if score is None or discontinuity:
            self.reset()
        self.last_time = timestamp
        self.last_box = box
        if score is None:
            return
        self.history.append((timestamp, score))
        while self.history and (timestamp-self.history[0][0] >= 2 or len(self.history) > 10):
            self.history.popleft()
        self.score = score
        alarm = False
        if self.name == 'single_frame':
            self.ready = True
            alarm = score >= self.threshold
        elif self.name == 'two_stage_guarded':
            self.two.update(score, timestamp)
            self.ready = self.two.state == 'warning' or len(self.history) == 10
            alarm = self.two.state == 'warning'
        elif self.name == 'ema_10':
            result = self.ema.update(score, timestamp, box)
            self.score = result['ema_score']
            self.ready = result['n_frames'] == 10
            alarm = result['state'] == 'camera_glasses'
        else:
            self.ready = len(self.history) == 10
            values = [p for _, p in self.history]
            if self.name == 'mean_10':
                self.score = sum(values)/len(values)
                alarm = self.ready and self.score >= self.threshold
            else:
                required = int(self.name.split('_')[1])
                self.score = sum(p >= self.threshold for p in values)/len(values)
                alarm = self.ready and sum(p >= self.threshold for p in values) >= required
        if alarm and self.first_warning is None:
            self.first_warning = timestamp


def replay(rows, policy, scenario='original', threshold=.5, alpha=.3):
    rule = Policy(policy, threshold, alpha)
    valid = 0
    for index, row in enumerate(rows):
        score = row['score']
        if scenario == 'missing_all' or (scenario == 'missing_middle_one' and index == 4) \
                or (scenario == 'missing_middle_two' and index in (4, 5)):
            score = None
        elif scenario == 'invert_middle_one' and index == 4 or scenario == 'invert_middle_two' and index in (4, 5):
            score = None if score is None else 1-score
        elif scenario not in ('original', 'missing_middle_one', 'missing_middle_two',
                              'missing_all', 'invert_middle_one', 'invert_middle_two'):
            raise ValueError('Unknown scenario')
        valid += score is not None
        rule.update(score, row['seconds'], row.get('box'))
    return dict(warning=rule.first_warning is not None, first_warning=rule.first_warning,
                ready_at_deadline=rule.ready, valid_frames=valid,
                score_at_deadline=rule.score,
                # A warning is an event and is never erased by a later missing frame.
                abstained=rule.first_warning is None and not rule.ready)


def aggregate(outcomes):
    labels = [int(row['label'] == 'camera_glasses') for row in outcomes]
    predictions = [int(row['warning']) for row in outcomes]
    if set(labels) != {0, 1}:
        raise ValueError('Both labels are required')
    result = metrics(labels, predictions, 0)
    # Hard alarm rules do not output calibrated class probabilities.
    result['loss'] = None
    result['loss_status'] = 'not_applicable_to_binary_warning_events'
    positives = [r for r in outcomes if r['label'] == 'camera_glasses']
    times = [r['first_warning'] for r in positives if r['warning']]
    result.update(n_abstained=sum(r['abstained'] for r in outcomes),
                  abstention_rate=sum(r['abstained'] for r in outcomes)/len(outcomes),
                  coverage=1-sum(r['abstained'] for r in outcomes)/len(outcomes),
                  median_first_warning_seconds=median(times) if times else None,
                  detected_positive_count=len(times),
                  timing_denominator='detected positives only; missed positives are censored',
                  camera_recall_including_abstentions=sum(r['warning'] for r in positives)/len(positives))
    return result
