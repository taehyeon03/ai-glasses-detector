"""Validate DETR source interventions while keeping weak labels explicit."""
import json
import math
from pathlib import Path

from camera_glasses.experiments.records import sha256


def validate_detr_evidence(root,summary,provenance):
    root=Path(root);config=json.loads((root/'config.json').read_text())
    if config!=provenance['config']:raise ValueError('Executed config changed')
    for field,file in [('predictions','predictions.jsonl'),('design','design.json'),('source_manifest','source-manifest.json')]:
        if sha256(root/file)!=summary[field+'_sha256']:raise ValueError(f'{field} changed')
    if provenance['source_manifest_sha256']!=summary['source_manifest_sha256']:raise ValueError('Source snapshot changed')
    designs=json.loads((root/'design.json').read_text())['records'];manifest=json.loads((root/'source-manifest.json').read_text())
    skipped=json.loads((root/'skipped.json').read_text())['records'] if (root/'skipped.json').exists() else []
    analyzed={r['sample_id'] for r in designs};excluded={r['sample_id'] for r in skipped}
    if analyzed & excluded or analyzed | excluded!={r['sample_id'] for r in manifest['records']}:raise ValueError('Sample coverage changed')
    def key(row):return tuple(row.get(k) for k in ['sample_id','name','scale','operator','region','ix','iy'])
    expected={key(dict(spec,sample_id=d['sample_id'])) for d in designs for spec in d['specs']};found=set();originals={};count=0
    for d in designs:
        for spec in d['specs']:
            if spec['name'] in ['grid','coarse']:
                b=spec['box'];side=spec['side']
                if b[2]-b[0]!=side or b[3]-b[1]!=side:raise ValueError('Intervention area changed')
        for scale in range(len(config['patch_fractions'])):
            specs=[s for s in d['specs'] if s['name']=='grid' and s['scale']==scale]
            if d['local_scan_available'] and len(specs)!=3*config['grid_points']**2*len(config['operators']):raise ValueError('Incomplete local grid')
            if specs and len({s['side'] for s in specs})!=1:raise ValueError('Unmatched local source area')
        if len([s for s in d['specs'] if s['name']=='coarse'])!=config['coarse_grid_points']**2*len(config['coarse_operators']):raise ValueError('Incomplete whole-source grid')
    for line in (root/'predictions.jsonl').open():
        row=json.loads(line);count+=1;k=key(row)
        if k in found:raise ValueError('Repeated prediction')
        found.add(k)
        if not 0<=row['probability']<=1 or not math.isfinite(row['margin']):raise ValueError('Invalid score')
        if row['name']=='original':originals[row['sample_id']]=row
        else:
            base=originals[row['sample_id']];sign=1 if row['label']==1 else -1
            if row['original_query']!=base['selected_query'] or row['query_changed']!=(row['selected_query']!=base['selected_query']):raise ValueError('Query control changed')
            for source,drop in [('probability','correct_probability_drop'),('margin','correct_margin_drop'),('fixed_query_probability','fixed_query_correct_probability_drop')]:
                if abs(sign*(base[source]-row[source])-row[drop])>1e-6:raise ValueError('Incorrect effect calculation')
                if row['changed_model_channel_values']==0 and abs(base[source]-row[source])>1e-6:raise ValueError('Unchanged input changed scores')
    if found!=expected or count!=summary['n_predictions'] or len(originals)!=summary['n_images']:raise ValueError('Missing prediction coverage')
    if summary['training_performed'] or summary['independent_final_test'] or summary['physical_component_claim_supported']:raise ValueError('Unsupported interpretation claim')
    return dict(valid=True,images=len(originals),excluded=len(excluded),predictions=count,equal_source_area_verified=True,no_op_invariance_verified=True,query_controls_verified=True,training_epochs=0,independent_final_tests=0,jetson_validation='pending')
