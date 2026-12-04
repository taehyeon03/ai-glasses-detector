"""Compare temporal decision rules on stored per-frame scores of the 11 validation clips.

Threshold stays 0.5 for every rule. Frames without a face (camera_score None) are skipped,
except in the 'current' rule, which reproduces the Nano EMA with reset.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

T = .5
root = Path(sys.argv[1])
models = ['dino-max-s42', 'detr-wide-roi-s42', 'mobilenet-crop-s44']
summary = json.loads((root / 'summary.json').read_text())


def ema_final(scores, alpha=.3):
    v = None
    for s in scores:
        v = s if v is None else alpha * s + (1 - alpha) * v
    return v


def sliding_ema_alarm(frames, alpha=.3, n=10, need=10):
    """Causal: EMA over the last n scored frames; alarm when ready and >= T. Missing frames skipped."""
    hist = []
    for t, s in frames:
        hist.append(s); hist = hist[-n:]
        if len(hist) >= need and ema_final(hist, alpha) >= T:
            return t
    return None


def k_of_n_alarm(frames, k, n):
    hist = []
    for t, s in frames:
        hist.append(s >= T); hist = hist[-n:]
        if len(hist) == n and sum(hist) >= k:
            return t
    return None


def two_stage_alarm(frames):
    """대필 rule: 2 of last 4 positives -> suspicion; then 2 of the next non-overlapping 4 -> warning; fail -> reset."""
    state, hist, confirm = 'idle', [], []
    for t, s in frames:
        p = s >= T
        if state == 'idle':
            hist.append(p); hist = hist[-4:]
            if sum(hist) >= 2:
                state, confirm = 'suspect', []
        else:
            confirm.append(p)
            if sum(confirm) >= 2:
                return t
            if len(confirm) == 4:
                state, hist = 'idle', []
    return None


rules = {
    'current: EMA reset on miss (Nano)': None,
    'clip end: mean of scored frames': lambda f: sum(s for _, s in f) / len(f) >= T,
    'clip end: EMA a=0.3, skip misses': lambda f: ema_final([s for _, s in f]) >= T,
    'clip end: EMA a=0.1, skip misses': lambda f: ema_final([s for _, s in f], .1) >= T,
    'clip end: majority (>=50% frames)': lambda f: sum(s >= T for _, s in f) >= len(f) / 2,
    'clip end: >=70% frames': lambda f: sum(s >= T for _, s in f) >= .7 * len(f),
    'alarm: any single frame': lambda f: k_of_n_alarm(f, 1, 1) is not None,
    'alarm: sliding EMA 10 (skip misses)': lambda f: sliding_ema_alarm(f) is not None,
    'alarm: 6 of last 10': lambda f: k_of_n_alarm(f, 6, 10) is not None,
    'alarm: 7 of last 10': lambda f: k_of_n_alarm(f, 7, 10) is not None,
    'alarm: 3 of last 5': lambda f: k_of_n_alarm(f, 3, 5) is not None,
    'alarm: 2-stage (대필 rule)': lambda f: two_stage_alarm(f) is not None,
}
alarm_time = {
    'alarm: sliding EMA 10 (skip misses)': sliding_ema_alarm,
    'alarm: 6 of last 10': lambda f: k_of_n_alarm(f, 6, 10),
    'alarm: 7 of last 10': lambda f: k_of_n_alarm(f, 7, 10),
    'alarm: 3 of last 5': lambda f: k_of_n_alarm(f, 3, 5),
    'alarm: 2-stage (대필 rule)': two_stage_alarm,
    'alarm: any single frame': lambda f: k_of_n_alarm(f, 1, 1),
}


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.


out = {}
for m in models:
    clips = defaultdict(list); label = {}
    for line in (root / f'{m}.frames.jsonl').open():
        r = json.loads(line)
        label[r['clip']] = r['label']
        if r['camera_score'] is not None:
            clips[r['clip']].append((r['t'], r['camera_score']))
    current = {c['clip']: c['final_state'] for c in summary['models'][m]['clips']}
    out[m] = {}
    for name, rule in rules.items():
        res = {}
        for clip in sorted(label):
            if rule is None:
                st = current[clip]
                res[clip] = None if st not in ('camera_glasses', 'ordinary_glasses') else st == 'camera_glasses'
            else:
                res[clip] = rule(clips[clip])
        tp = sum(v is True and label[c] == 'camera_glasses' for c, v in res.items())
        fn = sum(v is False and label[c] == 'camera_glasses' for c, v in res.items())
        fp = sum(v is True and label[c] == 'ordinary_glasses' for c, v in res.items())
        tn = sum(v is False and label[c] == 'ordinary_glasses' for c, v in res.items())
        ab = sum(v is None for v in res.values())
        times = []
        if name in alarm_time:
            for c in sorted(label):
                if label[c] == 'camera_glasses':
                    times.append(alarm_time[name](clips[c]))
        wrong = [c.replace('.mp4', '') for c, v in res.items() if v is not None and v != (label[c] == 'camera_glasses')]
        out[m][name] = dict(TP=tp, FN=fn, FP=fp, TN=tn, abstain=ab,
                            macro_f1=(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
                            wrong=wrong, camera_alarm_seconds=times)

print(json.dumps(dict(threshold=T, note='post-hoc comparison on 11 development clips; no threshold tuning', results=out), ensure_ascii=False, indent=1))
