"""Run a frozen post-hoc comparison without opening videos or changing weights."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys

from camera_glasses.data.source_permissions import assert_dataset
from camera_glasses.evaluation.temporal_policies import aggregate, replay
from camera_glasses.experiments.records import sha256, write_json

ROOT = Path(__file__).resolve().parents[2]


def load_inputs(config):
    manifest = json.loads((ROOT/config['manifest']).read_text())
    assert_dataset(manifest)
    selected = json.loads((ROOT/config['selection']).read_text())['inspection_ids']
    if selected != [w['inspection_id'] for w in manifest['windows']]:
        raise ValueError('Manifest differs from frozen selection')
    frames = {r['frame_id']: r for r in manifest['frames']}
    if len(frames) != len(manifest['frames']):
        raise ValueError('Duplicate manifest frame')
    if (manifest['fps'], manifest['window_seconds'], manifest['required_frames']) != (5, 2, 10):
        raise ValueError('Unexpected protocol')
    windows = []
    for w in manifest['windows']:
        if len(w['frames']) != 10 or len(set(w['frames'])) != 10 or w['state'] != 'exported':
            raise ValueError('Incomplete or duplicate inspection')
        for i, key in enumerate(w['frames']):
            if abs(frames[key]['media_time']-(w['start']+i/5)) > 1e-6:
                raise ValueError('Incorrect frame timestamp')
        windows.append(w)
    streams = {}
    for model, source in config['models'].items():
        scores = [json.loads(line) for line in (ROOT/source).read_text().splitlines()]
        keyed = {r['frame_id']: r for r in scores}
        if len(keyed) != len(scores) or set(keyed) != set(frames):
            raise ValueError('Scores must match all frozen frames exactly')
        for key, value in keyed.items():
            if value['rgb_sha256'] != frames[key]['rgb_sha256']:
                raise ValueError('RGB hash mismatch')
        streams[model] = [dict(inspection_id=w['inspection_id'], case_id=w['case_id'],
                              source_sha256=w['source_sha256'], label=w['label'],
                              rows=[dict(seconds=frames[key]['media_time']-w['start'],
                                         score=keyed[key]['camera_score']) for key in w['frames']]) for w in windows]
    return manifest, streams


def compare(config):
    manifest, streams = load_inputs(config)
    report, outcomes = {}, {}
    for model, windows in streams.items():
        report[model], outcomes[model] = {}, {}
        for scenario, policy in itertools.product(config['scenarios'], config['policies']):
            rows = [dict(inspection_id=w['inspection_id'], case_id=w['case_id'], label=w['label'],
                         **replay(w['rows'], policy, scenario, config['threshold'], config['alpha'])) for w in windows]
            report[model].setdefault(scenario, {})[policy] = aggregate(rows)
            outcomes[model].setdefault(scenario, {})[policy] = rows
    return report, outcomes


def paired_bootstrap(config, outcomes):
    result = {}
    for model, scenarios in outcomes.items():
        original = scenarios['original']
        cases = defaultdict(list)
        for row in original['ema_10']:
            if row['case_id'] not in cases[row['label']]:
                cases[row['label']].append(row['case_id'])
        result[model] = {}
        for other in config['policies']:
            if other == 'ema_10':
                continue
            rng = random.Random(config['seed'])
            differences = []
            for _ in range(config['bootstrap_repeats']):
                draw = [rng.choice(keys) for keys in cases.values() for _ in keys]
                a = [r for case in draw for r in original['ema_10'] if r['case_id'] == case]
                b = [r for case in draw for r in original[other] if r['case_id'] == case]
                differences.append(aggregate(a)['macro_f1']-aggregate(b)['macro_f1'])
            differences.sort()
            n = len(differences)
            result[model][other] = dict(ema_minus_other_macro_f1=aggregate(original['ema_10'])['macro_f1']-aggregate(original[other])['macro_f1'],
                                        conditional_video_bootstrap_95_interval=[differences[int(.025*n)], differences[min(int(.975*n), n-1)]],
                                        n_source_videos=sum(map(len, cases.values())), repeats=n,
                                        caution='Post-hoc, unadjusted, only three source videos per class; not proof of general superiority')
    return result


def validate_run(root, summary=None, provenance=None):
    root = Path(root)
    provenance = provenance or json.loads((root/'provenance.json').read_text())
    for path, digest in provenance['input_sha256'].items():
        if sha256(ROOT/path) != digest:
            raise ValueError('Input changed: '+path)
    for path, digest in provenance['code_sha256'].items():
        if sha256(ROOT/path) != digest:
            raise ValueError('Source changed: '+path)
    config = json.loads((root/'config.json').read_text())
    if config != provenance['config']:
        raise ValueError('Configuration changed')
    for name, digest in provenance['output_sha256'].items():
        if sha256(root/name) != digest:
            raise ValueError('Output changed: '+name)
    report, outcomes = compare(config)
    if report != json.loads((root/'comparison.json').read_text()) or outcomes != json.loads((root/'outcomes.json').read_text()):
        raise ValueError('Replay is not reproducible')
    expected = len(config['models'])*len(config['policies'])*len(config['scenarios'])
    return dict(valid=True, model_policy_scenario_comparisons=expected, replayed_without_media=True,
                training_metrics='not_applicable', frames_per_model=70, independent_source_videos=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    config = json.loads(Path(args.config).read_text())
    write_json(root/'status.json', dict(state='running', started_at=started))
    write_json(root/'config.json', config)
    sources = [config['manifest'], config['selection'], 'data_manifests/video/approved_sources_20261202.json', *config['models'].values()]
    code = ['camera_glasses/evaluation/temporal_policies.py', 'camera_glasses/evaluation/temporal_decision.py',
            'pipeline/two_stage_warning.py', 'tools/evaluation/compare_temporal_policies.py']
    provenance = dict(git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      git_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
                      command=sys.argv, config=config, started_at=started, python=sys.version, platform=platform.platform(),
                      input_sha256={p: sha256(ROOT/p) for p in sources}, code_sha256={p: sha256(ROOT/p) for p in code})
    for p in code:
        target = root/'source'/p
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/p).read_bytes())
    try:
        report, outcomes = compare(config)
        write_json(root/'comparison.json', report)
        write_json(root/'outcomes.json', outcomes)
        write_json(root/'paired-bootstrap.json', paired_bootstrap(config, outcomes))
        summary = dict(method=config['method'], n_models=len(config['models']), n_policies=len(config['policies']),
                       n_scenarios=len(config['scenarios']), n_inspections=7, n_videos=6,
                       training_metrics='not_applicable; frozen score replay', evaluation_role='post-hoc development',
                       completed_at=datetime.now(timezone.utc).isoformat())
        write_json(root/'summary.json', summary)
        provenance['output_sha256'] = {p: sha256(root/p) for p in ('comparison.json', 'outcomes.json', 'paired-bootstrap.json', 'summary.json')}
        write_json(root/'provenance.json', provenance)
        write_json(root/'validation.json', validate_run(root))
        write_json(root/'status.json', dict(state='completed'))
        print(json.dumps(summary))
    except Exception as exc:
        write_json(root/'provenance.json', provenance)
        write_json(root/'status.json', dict(state='failed', error=str(exc)))
        raise


if __name__ == '__main__':
    main()
