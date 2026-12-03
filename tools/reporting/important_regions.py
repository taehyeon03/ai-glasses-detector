"""Aggregate region maps by video and seed, preserving pose and class."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from camera_glasses.evaluation.lens_statistics import cluster_interval
from camera_glasses.experiments.records import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, output = Path(args.run), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((root/'config.json').read_text())
    if json.loads((root/'status.json').read_text())['state'] != 'completed':
        raise ValueError('Inference incomplete')
    rows = [json.loads(line) for line in (root/'predictions.jsonl').read_text().splitlines()]
    groups = defaultdict(list)
    for row in rows:
        if row['name'] == 'grid':
            groups[row['sample_id'],row['kind'],row['seed'],row['scale'],row['operator'],row['region']].append(row)
    region_rows = []
    for key, values in groups.items():
        sid,kind,seed,scale,operator,region = key
        if len(values) != config['grid_points']**2:
            raise ValueError('Missing grid positions')
        meta = values[0]
        record = {k:meta[k] for k in ['sample_id','case_id','label','view']}
        record.update(kind=kind,seed=seed,scale=scale,operator=operator,region=region,
            probability_mean=float(np.mean([v['correct_probability_drop'] for v in values])),
            margin_mean=float(np.mean([v['correct_margin_drop'] for v in values])),
            probability_peak=max(v['correct_probability_drop'] for v in values),
            positive_locations=sum(v['correct_probability_drop'] > 0 for v in values))
        region_rows.append(record)
    summary = dict(method='source_region_scan',exploratory=True,training_performed=False,
        independent_final_test=False,nano_validation='pending',
        physical_component_claim_supported=False,
        unit='probability differences; multiply by 100 for percentage points; margin is a separate logit difference',
        interpretation='Regions are geometric crop locations. No region name establishes a physical component. Peak values are selected from the same grid.',
        n_images=len({r['sample_id'] for r in region_rows}),n_predictions=len(rows),
        skipped=json.loads((root/'skipped.json').read_text())['records'],
        region_names=['image_left','between_eyes','image_right'],
        predictions_sha256=sha256(root/'predictions.jsonl'),design_sha256=sha256(root/'design.json'),
        source_manifest_sha256=sha256(root/'source-manifest.json'),cohorts={})
    bootstrap_config = dict(config,primary_family_size=24)
    for label in [0,1]:
        for pose in ['all','frontal_or_nearfrontal','oblique','side','uncertain']:
            subset = [r for r in region_rows if r['label']==label and (pose=='all' or r['view']==pose)]
            if not subset:
                continue
            cohort = summary['cohorts'][f'{label}/{pose}'] = {}
            for kind in config['models']:
                for scale in range(len(config['patch_fractions'])):
                    for operator in config['operators']:
                        selected = [r for r in subset if r['kind']==kind and r['scale']==scale and r['operator']==operator]
                        result = {}
                        for metric in ['probability_mean','margin_mean','probability_peak']:
                            result[metric] = {}
                            for region in range(3):
                                adjusted = [dict(r,joint_probability_drop=r[metric]) for r in selected if r['region']==region]
                                interval = cluster_interval(adjusted,'joint_drop',bootstrap_config)
                                if metric == 'margin_mean':
                                    interval['unit']='correct-class logit margin difference'
                                result[metric][str(region)] = interval
                        paired = defaultdict(dict)
                        for r in selected:
                            paired[r['sample_id'],r['seed']][r['region']] = r
                        result['paired_probability_mean_differences'] = {}
                        for a,b in [(0,1),(0,2),(1,2)]:
                            differences = [dict(rr[a],joint_probability_drop=rr[a]['probability_mean']-rr[b]['probability_mean']) for rr in paired.values() if a in rr and b in rr]
                            result['paired_probability_mean_differences'][f'{a}-{b}'] = cluster_interval(differences,'joint_drop',bootstrap_config)
                        cohort[f'{kind}/{scale}/{operator}'] = result
    write_json(root/'region-effects.json',dict(records=region_rows))
    summary['region_effects_sha256']=sha256(root/'region-effects.json')
    write_json(root/'summary.json',summary)
    write_json(output/'summary.json',summary)
    # Display the same source-area scale and probability range in all panels.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    figure, axes = plt.subplots(2,3,figsize=(12.5,7),squeeze=False)
    display=[]
    frontal_available = any(r['label'] == 1 and r['view'] == 'frontal_or_nearfrontal' for r in rows)
    display_cohort = 'frontal_or_nearfrontal' if frontal_available else 'all'
    for ki,kind in enumerate(config['models']):
        for region in range(3):
            matrix=np.zeros((config['grid_points'],config['grid_points']))
            cellgroups=defaultdict(list)
            for r in rows:
                if r.get('region')==region and r.get('scale')==0 and r['kind']==kind and r['label']==1 and (display_cohort == 'all' or r['view'] == display_cohort):
                    cellgroups[r['iy'],r['ix'],r['case_id']].append(r['correct_probability_drop'])
            for iy in range(config['grid_points']):
                for ix in range(config['grid_points']):
                    matrix[iy,ix]=100*np.mean([np.mean(v) for (y,x,c),v in cellgroups.items() if (y,x)==(iy,ix)])
            display.append((axes[ki,region],matrix,kind,region))
    limit=max(abs(m).max() for _,m,_,_ in display)
    for axis,matrix,kind,region in display:
        heat=axis.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit)
        axis.set_title(f'{kind}: {summary["region_names"][region]}',fontsize=10)
        axis.set_xticks(range(5));axis.set_yticks(range(5))
        axis.set_xlabel('Patch position: left to right')
        axis.set_ylabel('Patch position: top to bottom')
    figure.suptitle(f'Camera-glasses development images ({display_cohort}): equal-area source removal\nVideo-weighted mean over two fills and five seeds; small patch scale')
    figure.subplots_adjust(top=.85,wspace=.5,hspace=.5,right=.86)
    color_axis=figure.add_axes([.90,.22,.018,.56])
    figure.colorbar(heat,cax=color_axis,label='Correct-class probability drop (pp)')
    figure.text(.05,.015,'Exploratory sensitivity map. Crop locations are not confirmed lens/frame labels.',fontsize=10)
    figure.savefig(output/'region-sensitivity.svg',bbox_inches='tight')
    svg=output/'region-sensitivity.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    figure.savefig(output/'region-sensitivity.png',bbox_inches='tight',dpi=160)
    plt.close(figure)
    print(json.dumps(dict(images=summary['n_images'],predictions=summary['n_predictions'],cohorts=list(summary['cohorts']))))


if __name__=='__main__':
    main()
