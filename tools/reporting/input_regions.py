"""Summarize source metrics, paired video comparisons, and region perturbations."""
import argparse
import json
from pathlib import Path

import numpy as np

from camera_glasses.experiments.records import write_json

VIEWS = ['full_image', 'glasses_crop', 'local_parts']
LABELS = ['Whole photo', 'Glasses crop', 'Three local views']


def describe(values):
    values = np.array(values, dtype=float)
    return dict(mean=float(values.mean()), std=float(values.std(ddof=1)) if len(values)>1 else None,
                min=float(values.min()), max=float(values.max()), values=values.tolist())


def common_segments(models, names):
    indexes = {name:{(s['case_id'],s['index']):s for s in models[name]['segments']
                     if s['label'] in {'ordinary_glasses','camera_glasses'} and s['prediction'] is not None}
               for name in names}
    keys = set.intersection(*(set(value) for value in indexes.values()))
    return {name:[indexes[name][key] for key in sorted(keys)] for name in names}


def matrices(segments, cases):
    result = np.zeros((len(cases),2,2),dtype=int)
    for item in segments:
        result[cases.index(item['case_id']),int(item['label']=='camera_glasses'),int(item['prediction']=='camera_glasses')] += 1
    return result


def macro_f1(cm):
    values = []
    for k in range(2):
        denominator = cm[k].sum()+cm[:,k].sum()
        values.append(2*cm[k,k]/denominator if denominator else 0.)
    return float(np.mean(values))


def bootstrap_difference(matched, left, right, seeds, repeats=1000):
    cases = sorted({item['case_id'] for items in matched.values() for item in items})
    arrays = {(view,seed):matrices(matched[f'{view}-s{seed}'],cases) for view in [left,right] for seed in seeds}
    generator = np.random.default_rng(20261130)
    differences = []
    for _ in range(repeats):
        ids = generator.integers(0,len(cases),len(cases))
        scores = {view:np.mean([macro_f1(arrays[view,seed][ids].sum(0)) for seed in seeds]) for view in [left,right]}
        differences.append(scores[left]-scores[right])
    actual = np.mean([macro_f1(arrays[left,seed].sum(0))-macro_f1(arrays[right,seed].sum(0)) for seed in seeds])
    return dict(mean_difference=float(actual), interval95=np.quantile(differences,[.025,.975]).tolist(),
                n_videos=len(cases), repeats=repeats, unit='bootstrap videos; average over fixed training seeds')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--video',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    report = json.loads((Path(args.video)/'report.json').read_text())
    status = json.loads((Path(args.video)/'status.json').read_text())
    if status['state'] != 'completed' or status['n_videos'] != 19:
        raise ValueError('Expected the complete preregistered video set')
    seeds = sorted(int(p.name.rsplit('-s',1)[1]) for p in Path(args.source).glob('full_image-s*'))
    names = [f'{view}-s{seed}' for view in VIEWS for seed in seeds]
    matched = common_segments(report['models'],names)
    result = dict(label_status='provisional development videos; human review pending', seeds=seeds,
                  conditions={}, n_common_binary_segments=len(next(iter(matched.values()))))
    for view in VIEWS:
        source = [json.loads((Path(args.source)/f'{view}-s{seed}'/'summary.json').read_text()) for seed in seeds]
        field = [report['models'][f'{view}-s{seed}']['overall'] for seed in seeds]
        result['conditions'][view] = dict(
            source_validation_f1=describe([item['final']['validation']['macro_f1'] for item in source]),
            source_test_f1=describe([item['final']['test']['macro_f1'] for item in source]),
            video_f1=describe([macro_f1(matrices(matched[f'{view}-s{seed}'],sorted({s['case_id'] for s in matched[f'{view}-s{seed}']})).sum(0)) for seed in seeds]),
            raw_video_by_seed={str(seed):value for seed,value in zip(seeds,field)},
            confusion_by_seed={str(seed):matrices(matched[f'{view}-s{seed}'],sorted({s['case_id'] for s in matched[f'{view}-s{seed}']})).sum(0).tolist() for seed in seeds})
    result['paired_differences'] = {f'{left}_minus_{right}':bootstrap_difference(matched,left,right,seeds)
                                  for left,right in [('glasses_crop','full_image'),('local_parts','glasses_crop')]}
    result['transitions_seed42'] = {}
    for before,after in [('full_image','glasses_crop'),('glasses_crop','local_parts')]:
        changes=[]
        for a,b in zip(matched[f'{before}-s42'],matched[f'{after}-s42']):
            was_correct=a['prediction']==a['label']
            is_correct=b['prediction']==b['label']
            if was_correct != is_correct:
                changes.append(dict(case_id=a['case_id'],segment_index=a['index'],label=a['label'],
                                    before=a['prediction'],after=b['prediction'],corrected=is_correct))
        result['transitions_seed42'][f'{before}_to_{after}'] = dict(
            corrected=sum(item['corrected'] for item in changes),
            regressed=sum(not item['corrected'] for item in changes),changes=changes)
    result['reference_models'] = {name:report['models'][name]['overall'] for name in ['original_dino_parts','original_cnn_parts']}
    result['occlusion'] = json.loads((Path(args.video)/'occlusion-summary.json').read_text())
    write_json(output/'comparison.json',result)
    lines = ['# 입력 영역을 비교한 결과','',
             '영상 정답은 사람의 검수를 완료하지 않았다.','',
             '| 입력 | 합성 테스트 F1 | 영상 F1 | seed별 영상 F1 |',
             '| --- | --- | --- | --- |']
    for view,label in zip(VIEWS,LABELS):
        value = result['conditions'][view]
        def fmt(metric):return f"{metric['mean']:.2%} ± {metric['std']:.2%}"
        lines.append(f"| {label} | {fmt(value['source_test_f1'])} | {fmt(value['video_f1'])} | "+', '.join(f'{v:.2%}' for v in value['video_f1']['values'])+' |')
    lines += ['',f"영상 비교는 공통으로 판정한 이진 구간 {result['n_common_binary_segments']}개를 사용한다.",
              '±는 seed 3개에서 계산한 표본 표준편차다.',
              '독립적인 사람 72명에 대한 결과로 해석하지 않는다.',
              '', '| 차이 | F1 차이 | 영상을 다시 뽑아서 계산한 95% 구간 |',
              '| --- | --- | --- |']
    for key,value in result['paired_differences'].items():
        lines.append(f"| {key} | {value['mean_difference']*100:+.2f} pp | [{value['interval95'][0]*100:+.2f}, {value['interval95'][1]*100:+.2f}] pp |")
    lines += ['', '가림 효과는 카메라 클래스의 logit에서 일반 클래스의 logit을 뺀 값으로 계산한다.',
              '선택한 패치를 가린 감소량에서 임의 패치를 가린 감소량을 뺀다.',
              '아래 값은 프레임을 영상별로 평균한 뒤 영상에 같은 가중치를 부여한다.',
              '', '| 모델과 가림 | 임의 영역보다 추가로 감소한 margin | 95% 구간 |',
              '| --- | --- | --- |']
    for key,value in result['occlusion'].items():
        effect=value['excess_drop']
        lines.append(f"| {key} | {effect['mean']:.4f} | [{effect['interval95'][0]:.4f}, {effect['interval95'][1]:.4f}] |")
    lines += ['', '모델 사이의 margin 크기는 보정된 동일 척도가 아니다.',
              '가림 효과는 각 모델의 임의 영역 대조군과 비교해서 해석한다.',
              '이 결과로 선택한 영역이 실제 촬영용 렌즈라고 확정하지 않는다.',
              '부위 조건은 보는 범위와 패치 수가 함께 바뀐다.',
              '새로운 제품과 실제 착용 및 Nano에서의 평가는 아직 필요하다.']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    figure,axes=plt.subplots(1,2,figsize=(12,4.2))
    x=np.arange(3)
    for axis,metric,title in [(axes[0],'source_test_f1','Synthetic held-out test'),(axes[1],'video_f1','YouTube development set (unreviewed)')]:
        values=[result['conditions'][view][metric] for view in VIEWS]
        axis.bar(x,[value['mean']*100 for value in values],yerr=[value['std']*100 for value in values],
                 color=['#8c9aaf','#3f7b96','#2a9d8f'],capsize=5)
        for k,value in enumerate(values):
            axis.scatter(np.full(len(seeds),k)+np.linspace(-.08,.08,len(seeds)),np.array(value['values'])*100,color='#172337',s=20,zorder=3)
        axis.set_xticks(x,LABELS,rotation=12)
        axis.set_ylabel('Macro-F1 (%)')
        axis.set_ylim(0,100)
        axis.set_title(title)
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Frozen DINOv2, identical classifier, three training seeds')
    figure.tight_layout()
    figure.savefig(output/'input-comparison.svg')
    figure.savefig(output/'input-comparison.png',dpi=160)
    plt.close(figure)
    figure,axes=plt.subplots(1,2,figsize=(9,4.2),sharey=False)
    for axis,model,title in zip(axes,['dino','cnn'],['DINOv2','CNN']):
        values=[result['occlusion'][f'{model}_{kind}']['excess_drop'] for kind in ['mean','blur']]
        centers=np.array([value['mean'] for value in values])
        intervals=np.array([value['interval95'] for value in values])
        axis.vlines([0,1],intervals[:,0],intervals[:,1],color='#236b78')
        axis.scatter([0,1],centers,color='#236b78',zorder=3)
        axis.axhline(0,color='#657180',linewidth=1,linestyle='--')
        axis.set_xticks([0,1],['Mean fill','Blur'])
        axis.set_xlim(-.4,1.4)
        axis.set_ylabel('Extra margin drop vs. random cells')
        axis.set_title(title)
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Occlusion effects within each model; 95% video bootstrap intervals')
    figure.text(.5,.01,'The panels use different logit scales; compare controls within each model.',ha='center',fontsize=9)
    figure.tight_layout(rect=[0,.03,1,.94])
    figure.savefig(output/'occlusion-comparison.svg')
    figure.savefig(output/'occlusion-comparison.png',dpi=160)
    plt.close(figure)
    print(json.dumps(result['conditions'],indent=2))


if __name__=='__main__':main()
