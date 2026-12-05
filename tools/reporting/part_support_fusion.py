"""Let a camera-part detector support an existing classifier, and report every rule on the common sets.

User idea (2026-12-05): attach the camera-part branch to the repository's good models as a support, like an
OR gate or an AND gate. The base model keeps its own threshold 0.5. The part detector gets one threshold
t_part, chosen on the synthetic validation split only (part-alone FPR 5% on ordinary glasses).
Rules (a frame alarms when the rule says camera glasses):
  base     base >= 0.5                                    (reference)
  part     part >= t_part                                 (the part detector alone)
  or       base >= 0.5 or part >= t_part                  (support for recall)
  and      base >= 0.5 and part >= t_part                 (support against false alarms)
  shift    base >= theta_low if part >= t_part else base >= theta_high
           (the part evidence moves the base threshold; theta_low and theta_high are chosen on the synthetic
            validation split by macro-F1 among the grid, under NV FPR <= 5%; NV is validation-only)
A frame without a base or a part score counts as no evidence from that branch.
No test set takes part in any choice. NV numbers are validation numbers and are not final performance.
Input: --base and --part, each NAME=FOLDER: FOLDER holds comparison.csv (sets validation, N0, P1, N1),
       nv.csv, generated-set.csv, generated-kcy.csv and optionally synthetic-test.csv (set test).
       --manifest data_manifests/video/generated_wearing_20261204.json
Output: --out JSON (and a Markdown table next to it)
"""
import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

from tools.reporting.live_fpr_and_generated_recall import PERSON_ROLES, alarm_events, vote_states
from tools.reporting.model_comparison_report import load, threshold_at_fpr

FILES = ('comparison', 'nv', 'generated-set', 'generated-kcy', 'synthetic-test')
GRID = [i / 20 for i in range(1, 20)]


def read(folder):
    out = {}
    for name in FILES:
        path = Path(folder) / f'{name}.csv'
        if path.exists():
            out[name] = load(path)
    return out


def joined(base, part):
    """Pair base and part rows by (set, clip_id, frame_idx); keep the base row order."""
    index = {(r['set'], r['clip_id'], int(r['frame_idx'])): r['score'] for r in part}
    return [dict(r, base=r['score'], part=index.get((r['set'], r['clip_id'], int(r['frame_idx'])))) for r in base]


def decide(rule, row, t_part, low=None, high=None):
    b = row['base'] if row['base'] is not None else -1.
    p = row['part'] is not None and row['part'] >= t_part
    if rule == 'shift':
        return b >= (low if p else high)
    return {'base': b >= .5, 'part': p, 'or': b >= .5 or p, 'and': b >= .5 and p}[rule]


def with_decision(rows, rule, *args):
    return [dict(r, score=1. if decide(rule, r, *args) else 0.) for r in rows]


def rate(rows):
    return sum(r['score'] >= .5 for r in rows) / len(rows) if rows else None


def macro_f1(rows):
    tp = sum(r['label'] == 1 and r['score'] >= .5 for r in rows)
    fp = sum(r['label'] == 0 and r['score'] >= .5 for r in rows)
    fn = sum(r['label'] == 1 for r in rows) - tp
    tn = sum(r['label'] == 0 for r in rows) - fp
    f = lambda t, a, b: 2 * t / (2 * t + a + b) if t else 0.
    return (f(tp, fp, fn) + f(tn, fn, fp)) / 2


def report(sets, videos):
    out = {}
    for name in ('N0', 'N1', 'NV'):
        rows = sets.get(name, [])
        clips = defaultdict(list)
        for r in rows:
            clips[r['clip_id']].append(r)
        out[name] = dict(frames=len(rows), fpr=rate(rows), alarm_events=sum(alarm_events(g, .5) for g in clips.values()),
                         alarm_time_share=(sum(s == 'camera_glasses' for g in clips.values() for s in vote_states(g, .5)) / len(rows)) if rows else None)
    p1 = sets.get('P1', [])
    clips = defaultdict(list)
    for r in p1:
        clips[r['clip_id']].append(r)
    out['P1'] = dict(frames=len(p1), recall=rate(p1), clips_alarmed=sum(alarm_events(g, .5) > 0 for g in clips.values()), clips=len(clips))
    by_role = defaultdict(list)
    for r in sets.get('generated', []):
        by_role[videos[r['clip_id']]['role']].append(r)
    for role in PERSON_ROLES:
        out['generated_' + role] = dict(frames=len(by_role[role]), recall=rate(by_role[role]))
    test = sets.get('test', [])
    if test:
        out['synthetic_test'] = dict(frames=len(test), fpr=rate([r for r in test if r['label'] == 0]),
                                     recall=rate([r for r in test if r['label'] == 1]), macro_f1=macro_f1(test))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True, nargs='+', help='NAME=FOLDER')
    parser.add_argument('--part', required=True, help='NAME=FOLDER')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    videos = {Path(v['video']).stem: v for v in json.loads(Path(args.manifest).read_text())['videos']}
    part_name, part_folder = args.part.split('=', 1)
    part = read(part_folder)
    t_part = threshold_at_fpr([r for r in part['comparison'] if r['set'] == 'validation'], .05)
    results = dict(part=part_name, t_part=t_part, t_part_rule='synthetic validation FPR 5% of the part detector alone', models={})
    for spec in args.base:
        name, folder = spec.split('=', 1)
        base = read(folder)
        rows = {k: joined(base[k], part.get(k, [])) for k in base}
        sets = defaultdict(list)
        for k, rs in rows.items():
            for r in rs:
                sets['generated' if k.startswith('generated') else r['set']].append(r)
        validation, nv = sets['validation'], sets['NV']
        best = None
        for low, high in product(GRID, GRID):
            if low > high:
                continue
            nv_fpr = rate(with_decision(nv, 'shift', t_part, low, high))
            if nv_fpr is not None and nv_fpr > .05:
                continue
            f1 = macro_f1(with_decision(validation, 'shift', t_part, low, high))
            if best is None or f1 > best[0]:
                best = (f1, low, high)
        model = dict(shift_choice=None if best is None else dict(theta_low=best[1], theta_high=best[2], validation_macro_f1=best[0]),
                     part_coverage={k: sum(r['part'] is not None for r in v) / len(v) for k, v in sets.items() if v})
        for rule in ('base', 'part', 'or', 'and', 'shift'):
            if rule == 'shift' and best is None:
                model[rule] = None
                continue
            extra = (best[1], best[2]) if rule == 'shift' else ()
            decided = {k: with_decision(v, rule, t_part, *extra) for k, v in sets.items()}
            model[rule] = dict(validation_macro_f1=macro_f1(decided['validation']), **report(decided, videos))
        results['models'][name] = model
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False) + '\n')
    pct = lambda v: '—' if v is None else f'{v:.1%}'
    lines = [f'# 부품 탐지기({part_name})를 보조로 붙인 결과', '',
             f't_part = {t_part:.4g} (부품 탐지기 단독, 합성 validation FPR 5%)', '',
             '| 기반 모델 | 규칙 | 합성 val F1 | 합성 test FPR / Recall | N0 FPR | N1 FPR · 경보 | NV FPR · 경보 | P1 Recall · 클립 | 생성 Recall (본 사람 / 처음 본 사람) |',
             '|---|---|---:|---|---:|---|---|---|---|']
    for name, m in results['models'].items():
        for rule in ('base', 'part', 'or', 'and', 'shift'):
            r = m[rule]
            if r is None:
                lines.append(f'| {name} | {rule} | 조건을 만족하는 값 없음 ||||||||')
                continue
            st = r.get('synthetic_test')
            label = rule if rule != 'shift' else f"shift ({m['shift_choice']['theta_low']:.2f}/{m['shift_choice']['theta_high']:.2f})"
            lines.append(f"| {name} | {label} | {r['validation_macro_f1']:.3f} | {'—' if not st else pct(st['fpr']) + ' / ' + pct(st['recall'])} | "
                         f"{pct(r['N0']['fpr'])} | {pct(r['N1']['fpr'])} · {r['N1']['alarm_events']} | {pct(r['NV']['fpr'])} · {r['NV']['alarm_events']} | "
                         f"{pct(r['P1']['recall'])} · {r['P1']['clips_alarmed']}/{r['P1']['clips']} | "
                         f"{pct(r['generated_validation_seen_person']['recall'])} / {pct(r['generated_test_unseen_person']['recall'])} |")
    Path(args.out).with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
