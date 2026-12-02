"""Validate analysis records without inventing training epochs or binary F1."""
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_lens_run(root, summary, provenance):
    root = Path(root)
    config = json.loads((root / 'config.json').read_text())
    if config != provenance['config']:
        raise ValueError('Executed config differs from provenance')
    expected_heads = {f'{kind}-s{seed}' for kind in config['models'] for seed in config['seeds']}
    if set(provenance.get('head_sha256', {})) != expected_heads:
        raise ValueError('Missing frozen model identities')
    hashes = list(provenance['head_sha256'].values()) + [provenance.get('encoder_sha256', '')]
    if any(len(value) != 64 or any(c not in '0123456789abcdef' for c in value) for value in hashes):
        raise ValueError('Invalid model hashes')
    manifest_path = root / 'source-manifest.json'
    if digest(manifest_path) != provenance['manifest_sha256']:
        raise ValueError('Source annotation manifest changed')
    for name in ['effects', 'design', 'predictions']:
        path = root / (name + ('.jsonl' if name == 'predictions' else '.json'))
        if digest(path) != summary[name + '_sha256']:
            raise ValueError(f'{name} changed after summary')
    manifest = json.loads(manifest_path.read_text())
    effects = json.loads((root / 'effects.json').read_text())
    designs = json.loads((root / 'design.json').read_text())['records']
    analyzed = {r['sample_id'] for r in designs}
    skipped = {r['sample_id'] for r in effects['skipped']}
    if analyzed & skipped or analyzed | skipped != {r['sample_id'] for r in manifest['records']}:
        raise ValueError('Missing or duplicated sample coverage')
    if len(designs) != summary['n_analyzed_frames']:
        raise ValueError('Analysis support changed')
    combinations = [(kind, seed, state, operator) for kind in config['models']
                    for seed in config['seeds'] for state in ['trained', 'random_head']
                    for operator in config['operators']]
    found = [(r['sample_id'], r['kind'], r['seed'], r['head_state'], r['operator']) for r in effects['rows']]
    expected = {(sid, *combo) for sid in analyzed for combo in combinations}
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError('Incomplete or repeated intervention conditions')
    for design in designs:
        side = design['side']
        for box in design['boxes'] + [box for c in design['controls'] for group in ['random', 'texture'] for box in c[group]]:
            if box[2] - box[0] != side or box[3] - box[1] != side:
                raise ValueError('Unmatched intervention area')
    original = {}
    predictions = [json.loads(line) for line in (root / 'predictions.jsonl').read_text().splitlines()]
    for row in predictions:
        if not 0 <= row['probability'] <= 1 or not math.isfinite(row['margin']):
            raise ValueError('Invalid classifier output')
        key = (row['sample_id'], row['kind'], row['seed'], row['head_state'])
        if row['name'] == 'original':
            original[key] = row
        elif row['changed_local_channel_values'] == 0:
            base = original[key]
            if abs(row['probability'] - base['probability']) > 1e-6 or abs(row['margin'] - base['margin']) > 1e-6:
                raise ValueError('An unchanged active input changed the output')
    if summary['classification_metrics']['macro_f1'] is not None:
        raise ValueError('Positive-only assay must not claim binary macro-F1')
    if summary['training_performed'] or summary['independent_final_test']:
        raise ValueError('This run was neither training nor an independent final test')
    if any(g['unconditional_lens_claim_supported'] and not g['independent_camera_identity_confirmed']
           for g in summary['claim_gates'].values()):
        raise ValueError('Lens identity was not independently established')
    return dict(valid=True, method='lens_intervention_analysis', analyzed=len(analyzed),
                skipped=len(skipped), effect_conditions=len(found), predictions=len(predictions),
                no_op_invariance_verified=True, training_epochs=0, independent_final_tests=0,
                jetson_validation=summary['nano_validation'])
