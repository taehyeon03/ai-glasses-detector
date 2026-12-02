"""Report DETR removal sensitivity and candidate switching on development data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from camera_glasses.evaluation.lens_statistics import cluster_interval
from camera_glasses.experiments.records import metrics,sha256,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path(args.run);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    config=json.loads((root/'config.json').read_text());status=json.loads((root/'status.json').read_text())
    if status['state']!='completed':raise ValueError('Incomplete inference')
    rows=[json.loads(line) for line in (root/'predictions.jsonl').read_text().splitlines()]
    originals={r['sample_id']:r for r in rows if r['name']=='original'}
    designs={r['sample_id']:r for r in json.loads((root/'design.json').read_text())['records']}
    visibility={}
    for r in rows:
        if r['name']!='grid':continue
        d=designs[r['sample_id']];crop=d.get('input_source_box')
        if crop is None:fraction=1.
        else:
            b=r['box'];c=[round(x) for x in crop]
            area=max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))
            fraction=area/((b[2]-b[0])*(b[3]-b[1]))
        visibility[r['sample_id'],r['scale'],r['region'],r['ix'],r['iy']]=fraction
    groups=defaultdict(list)
    for row in rows:
        if row['name']=='grid':groups[row['sample_id'],row['scale'],row['operator'],row['region']].append(row)
    aggregates=[]
    for (sid,scale,operator,region),values in groups.items():
        if len(values)!=config['grid_points']**2:raise ValueError('Missing grid points')
        original=originals[sid]
        record={k:original[k] for k in ['sample_id','case_id','view','label','seed']}
        record.update(scale=scale,operator=operator,region=region,
            probability_mean=float(np.mean([r['correct_probability_drop'] for r in values])),
            fixed_query_mean=float(np.mean([r['fixed_query_correct_probability_drop'] for r in values])),
            margin_mean=float(np.mean([r['correct_margin_drop'] for r in values])),
            query_switch_fraction=float(np.mean([r['query_changed'] for r in values])))
        record['mean_fraction_inside_model_input']=float(np.mean([visibility[r['sample_id'],r['scale'],r['region'],r['ix'],r['iy']] for r in values]))
        aggregates.append(record)
    summary=dict(method='detr_removal_analysis',exploratory=True,training_performed=False,independent_final_test=False,
        physical_component_claim_supported=False,jetson_validation='pending',single_training_seed=42,
        n_images=len(originals),n_local_images=len({r['sample_id'] for r in aggregates}),n_predictions=len(rows),
        predictions_sha256=sha256(root/'predictions.jsonl'),design_sha256=sha256(root/'design.json'),
        source_manifest_sha256=sha256(root/'source-manifest.json'),
        video_predictions_sha256=sha256(root/'video-predictions.jsonl') if (root/'video-predictions.jsonl').exists() else None,input_zoom_factor=config.get('input_zoom_factor'),cohorts={})
    baseline=list(originals.values());truth=[r['label'] for r in baseline];scores=[r['probability'] for r in baseline]
    summary['development_frame_metrics']=metrics(truth,[int(p>=.5) for p in scores],float(np.mean([-np.log(max(p if y else 1-p,1e-12)) for p,y in zip(scores,truth)])))
    if set(truth)!={0,1}:
        summary['development_frame_metrics']['macro_f1']=None
        summary['development_frame_metrics']['false_positive_rate']=None
        summary['binary_f1_note']='Both source classes are required; no binary F1 is claimed from positive-only images.'
    for label in [0,1]:
        for pose in ['all','frontal_or_nearfrontal','oblique','side','uncertain']:
            subset=[r for r in aggregates if r['label']==label and (pose=='all' or r['view']==pose)]
            if not subset:continue
            cohort=summary['cohorts'][f'{label}/{pose}']={}
            for scale in range(len(config['patch_fractions'])):
                for operator in config['operators']:
                    selected=[r for r in subset if r['scale']==scale and r['operator']==operator]
                    result={}
                    for metric in ['probability_mean','fixed_query_mean','margin_mean','query_switch_fraction','mean_fraction_inside_model_input']:
                        result[metric]={}
                        for region in range(3):
                            values=[dict(r,joint_probability_drop=r[metric]) for r in selected if r['region']==region]
                            estimate=cluster_interval(values,'joint_drop',config)
                            estimate['unit']='logit margin difference' if metric=='margin_mean' else 'fraction or probability difference'
                            result[metric][str(region)]=estimate
                    paired=defaultdict(dict)
                    for r in selected:paired[r['sample_id']][r['region']]=r
                    result['paired_region_differences']={}
                    for a,b in [(0,1),(0,2),(1,2)]:
                        differences=[dict(rr[a],joint_probability_drop=rr[a]['probability_mean']-rr[b]['probability_mean']) for rr in paired.values()]
                        result['paired_region_differences'][f'{a}-{b}']=cluster_interval(differences,'joint_drop',config)
                    cohort[f'{scale}/{operator}']=result
    # The coarse peak is exploratory and is never used to select the checkpoint.
    combined=defaultdict(list);specs={}
    for r in rows:
        if r['name']=='coarse':
            key=r['sample_id'],r['ix'],r['iy'];combined[key].append(r['correct_probability_drop']);specs[key]=r
    peaks=[];decision_peaks=[]
    for sid,original in originals.items():
        keys=[key for key in combined if key[0]==sid]
        key=max(keys,key=lambda key:np.mean(combined[key]));r=specs[key]
        peaks.append(dict(sample_id=sid,case_id=r['case_id'],label=r['label'],view=r['view'],box=r['box'],selected_mean_drop=float(np.mean(combined[key])),selection='same-grid maximum over two coarse operators; not independently validated'))
        direction=1 if (original['probability']>=.5)==bool(original['label']) else -1
        decision_key=max(keys,key=lambda k:direction*np.mean(combined[k]))
        selected=specs[decision_key]
        decision_peaks.append(dict(sample_id=sid,case_id=selected['case_id'],truth=selected['label'],prediction=int(original['probability']>=.5),view=selected['view'],box=selected['box'],selected_predicted_class_drop=float(direction*np.mean(combined[decision_key])),selection='Supplementary post-inference diagnostic: maximum decrease in the original predicted class, not ground-truth class. Same-grid selection bias remains.'))
    summary['coarse_peaks']=peaks
    summary['predicted_class_peaks']=decision_peaks
    write_json(root/'summary.json',summary);write_json(output/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    figure,axes=plt.subplots(1,2,figsize=(10,4))
    matrices=[]
    for label in [0,1]:
        matrix=np.zeros((9,9))
        for iy in range(9):
            for ix in range(9):
                by_case=defaultdict(list)
                for r in rows:
                    if r['name']=='coarse' and r['view']=='frontal_or_nearfrontal' and r['label']==label and (r['iy'],r['ix'])==(iy,ix):by_case[r['case_id']].append(r['correct_probability_drop'])
                matrix[iy,ix]=100*np.mean([np.mean(v) for v in by_case.values()]) if by_case else np.nan
        matrices.append(matrix)
    limit=max(np.nanmax(abs(m)) for m in matrices if np.isfinite(m).any())
    for axis,label,matrix in zip(axes,['Ordinary glasses','Camera glasses'],matrices):
        if not np.isfinite(matrix).any():
            axis.text(.5,.5,'No approved source class',ha='center',va='center',transform=axis.transAxes);axis.set_axis_off();continue
        heat=axis.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit);axis.set_title(label);axis.set_xlabel('Position across the full source');axis.set_ylabel('Position down the full source')
    figure.subplots_adjust(right=.82,top=.82,bottom=.18,wspace=.5);coloraxis=figure.add_axes([.87,.24,.02,.5]);figure.colorbar(heat,cax=coloraxis,label='Correct-class probability drop (pp)')
    condition='full frame' if config.get('input_zoom_factor') is None else f'input zoom {config["input_zoom_factor"]}'
    figure.suptitle(f'DETR source-space sensitivity: {condition}')
    figure.text(.05,.04,'Video-weighted. Coarse Telea/mean masks. A location is not a confirmed physical component.',fontsize=9)
    figure.savefig(output/'detr-full-frame.svg');figure.savefig(output/'detr-full-frame.png',dpi=160);plt.close(figure)
    p=output/'detr-full-frame.svg';p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    figure,axes=plt.subplots(1,3,figsize=(11,4));matrices=[]
    for region in range(3):
        matrix=np.zeros((5,5))
        for iy in range(5):
            for ix in range(5):
                by_case=defaultdict(list)
                for r in rows:
                    if r['name']=='grid' and r['scale']==0 and r['region']==region and r['view']=='frontal_or_nearfrontal' and r['label']==1 and (r['iy'],r['ix'])==(iy,ix):by_case[r['case_id']].append(r['correct_probability_drop'])
                matrix[iy,ix]=100*np.mean([np.mean(v) for v in by_case.values()])
        matrices.append(matrix)
    limit=max(abs(m).max() for m in matrices)
    for axis,name,matrix in zip(axes,['Image left','Between eyes','Image right'],matrices):
        heat=axis.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit);axis.set_title(name);axis.set_xlabel('Local patch position')
    figure.subplots_adjust(right=.84,top=.80,bottom=.18,wspace=.5);coloraxis=figure.add_axes([.89,.24,.015,.5]);figure.colorbar(heat,cax=coloraxis,label='Camera probability drop (pp)')
    figure.suptitle(f'DETR local source masks: {condition}; frontal camera-glasses development images')
    figure.text(.05,.04,'Small equal-area masks. Video-weighted. Crop visibility differs under zoom 1. Physical parts remain unconfirmed.',fontsize=9)
    figure.savefig(output/'detr-local-regions.svg');figure.savefig(output/'detr-local-regions.png',dpi=160);plt.close(figure)
    p=output/'detr-local-regions.svg';p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    print(json.dumps(dict(images=summary['n_images'],local=summary['n_local_images'],frame_f1=summary['development_frame_metrics']['macro_f1'])))


if __name__=='__main__':main()
