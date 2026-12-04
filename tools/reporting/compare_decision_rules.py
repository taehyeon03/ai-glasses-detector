"""Four alarm rules on the 11 validation clips, causal, threshold 0.5.

Missing frames (no face): 'skip' drops them; 'negative' treats them as score 0 (대필 code behaviour).
"""
import json, sys
from collections import defaultdict
from pathlib import Path

T = .5
root = Path(sys.argv[1])
models = ['dino-max-s42', 'detr-wide-roi-s42', 'mobilenet-crop-s44']


def mean10(f):
    h = []
    for t, s in f:
        h = (h + [s])[-10:]
        if len(h) == 10 and sum(h) / 10 >= T:
            return t


def vote7of10(f):
    h = []
    for t, s in f:
        h = (h + [s >= T])[-10:]
        if len(h) == 10 and sum(h) >= 7:
            return t


def run3(f):
    n = 0
    for t, s in f:
        n = n + 1 if s >= T else 0
        if n >= 3:
            return t


def two_stage(f):
    state, h, c = 'clear', [], []
    for t, s in f:
        p = s >= T
        if state == 'clear':
            h = (h + [p])[-4:]
            if sum(h) >= 2:
                state, c = 'suspected', []
        else:
            c.append(p)
            if sum(c) >= 2:
                return t
            if len(c) == 4:
                state, h = 'clear', []


rules = {'단순 평균 (10장)': mean10, '다수결 (10장 중 7장)': vote7of10, '연속 3장': run3, '2단계 확인': two_stage}
result = {}
for policy in ['skip', 'negative']:
    for m in models:
        clips = defaultdict(list); label = {}
        for line in (root / f'{m}.frames.jsonl').open():
            r = json.loads(line); label[r['clip']] = r['label']
            s = r['camera_score']
            if s is None:
                if policy == 'skip':
                    continue
                s = 0.
            clips[r['clip']].append((r['t'], s))
        for name, rule in rules.items():
            alarms = {c: rule(clips[c]) for c in sorted(label)}
            cam = [c for c in sorted(label) if label[c] == 'camera_glasses']
            ordi = [c for c in sorted(label) if label[c] == 'ordinary_glasses']
            tp = sum(alarms[c] is not None for c in cam); fn = len(cam) - tp
            fp = sum(alarms[c] is not None for c in ordi); tn = len(ordi) - fp
            f1 = lambda a, b, c: 2 * a / (2 * a + b + c) if a else 0.
            result.setdefault(policy, {}).setdefault(m, {})[name] = dict(
                TP=tp, FN=fn, FP=fp, TN=tn, macro_f1=(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
                missed=[c[:-4] for c in cam if alarms[c] is None],
                false_alarms=[c[:-4] for c in ordi if alarms[c] is not None],
                alarm_seconds={c[:-4]: alarms[c] for c in cam})
print(json.dumps(result, ensure_ascii=False, indent=1))
