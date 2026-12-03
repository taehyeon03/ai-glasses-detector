"""Check complete coverage and identities for source region scans."""
import json
import math
from pathlib import Path

from camera_glasses.evaluation.region_scan import grid_boxes
from camera_glasses.experiments.records import sha256


def validate_region_scan(root, summary, provenance):
    root=Path(root)
    config=json.loads((root/'config.json').read_text())
    if config!=provenance['config']:
        raise ValueError('Config changed')
    if set(provenance['head_sha256'])!={f'{kind}-s{seed}' for kind in config['models'] for seed in config['seeds']}:
        raise ValueError('Missing model identity')
    for value in list(provenance['head_sha256'].values())+[provenance['encoder_sha256']]:
        if len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid model hash')
    for key,filename in [('predictions','predictions.jsonl'),('design','design.json'),('source_manifest','source-manifest.json'),('region_effects','region-effects.json')]:
        if sha256(root/filename)!=summary[key+'_sha256']:
            raise ValueError(f'{key} changed')
    if sha256(root/'source-manifest.json')!=provenance['manifest_sha256']:
        raise ValueError('Manifest changed')
    manifest=json.loads((root/'source-manifest.json').read_text())
    designs=json.loads((root/'design.json').read_text())['records']
    skipped=json.loads((root/'skipped.json').read_text())['records']
    analyzed_ids={r['sample_id'] for r in designs}
    skipped_ids={r['sample_id'] for r in skipped}
    if analyzed_ids & skipped_ids or analyzed_ids | skipped_ids != {r['sample_id'] for r in manifest['records']} or len(designs)+len(skipped)!=len(manifest['records']):
        raise ValueError('Sample coverage changed')
    expected=set()
    for design in designs:
        sid=design['sample_id']
        expected_specs=[dict(name='original'),dict(name='identity')]
        for scale,fraction in enumerate(config['patch_fractions']):
            for patch in grid_boxes(design['crops'],design['shape'],config['grid_points'],fraction):
                for operator in config['operators']:
                    expected_specs.append(dict(patch,scale=scale,operator=operator,name='grid'))
        if expected_specs!=design['specs']:
            raise ValueError('Score-blind geometry changed')
        for kind in config['models']:
            for seed in config['seeds']:
                for spec in expected_specs:
                    expected.add((sid,kind,seed,spec['name'],spec.get('scale'),spec.get('operator'),spec.get('region'),spec.get('ix'),spec.get('iy')))
    found=set();original={};n=0
    for line in (root/'predictions.jsonl').open():
        row=json.loads(line);n+=1
        key=tuple(row.get(k) for k in ['sample_id','kind','seed','name','scale','operator','region','ix','iy'])
        if key in found:
            raise ValueError('Repeated prediction')
        found.add(key)
        if not 0<=row['probability']<=1 or not math.isfinite(row['margin']):
            raise ValueError('Invalid scores')
        identity=(row['sample_id'],row['kind'],row['seed'])
        if row['name']=='original': original[identity]=row
        else:
            base=original[identity]
            sign=1 if row['label']==1 else -1
            for source,drop in [('probability','correct_probability_drop'),('margin','correct_margin_drop')]:
                if abs(sign*(base[source]-row[source])-row[drop])>1e-6:
                    raise ValueError('Incorrect score difference')
                if row['changed_local_channel_values']==0 and abs(row[source]-base[source])>1e-6:
                    raise ValueError('Unchanged active input changed scores')
    if found!=expected or n!=summary['n_predictions']:
        raise ValueError('Incomplete scan predictions')
    if summary['training_performed'] or summary['independent_final_test'] or summary['physical_component_claim_supported']:
        raise ValueError('Unsupported training, test or component claim')
    return dict(valid=True,method='source_region_scan',images=len(designs),skipped=len(skipped),predictions=n,
                complete_equal_area_grid=True,no_op_invariance_verified=True,
                training_epochs=0,independent_final_tests=0,jetson_validation='pending')
