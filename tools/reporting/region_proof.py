"""Present the preregistered control and the follow-up without a lens claim."""
import argparse
import json
from pathlib import Path
import numpy as np


def save(figure,root,name):
    svg=root/f'{name}.svg';figure.savefig(svg)
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    figure.savefig(root/f'{name}.png',dpi=160)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.results);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    first=json.loads((root/'first_stage/video/evidence.json').read_text())
    follow=json.loads((root/'follow_up/video/evidence.json').read_text())
    gradient=json.loads((root/'gradient_probe/result.json').read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    layouts=['anatomical','uniform','random_17','random_29','random_43']
    labels=['Anatomical','Uniform','Random 17','Random 29','Random 43']
    figure,axes=plt.subplots(1,2,figsize=(12.5,4.4),gridspec_kw=dict(width_ratios=[1.3,1]))
    values=[first['conditions'][name] for name in layouts];x=np.arange(5)
    axes[0].bar(x,[v['mean']*100 for v in values],yerr=[v['std']*100 for v in values],capsize=4,
                color=['#2a9d8f','#8a9bb3','#5386a0','#5386a0','#5386a0'])
    for i,value in enumerate(values):axes[0].scatter(i+np.linspace(-.12,.12,5),np.array(list(value['by_seed'].values()))*100,color='#172337',s=15,zorder=3)
    axes[0].set_xticks(x,labels,rotation=15);axes[0].set_ylim(0,100);axes[0].set_ylabel('Macro-F1 (%)')
    axes[0].set_title('Same crop count, dimensions, encoder and classifier')
    effect=first['primary'];center=effect['mean_difference']*100
    intervals=np.array([effect['video_bootstrap_interval95'],effect['video_and_seed_bootstrap_interval95']])*100
    axes[1].hlines([1,0],intervals[:,0],intervals[:,1],color='#236b78');axes[1].scatter([center,center],[1,0],color='#236b78')
    axes[1].axvline(0,color='#68717b',linestyle='--');axes[1].set_yticks([1,0],['Videos','Videos + seeds'])
    axes[1].set_xlabel('F1 difference (percentage points)');axes[1].set_ylim(-.6,1.6)
    axes[1].set_title('Anatomical minus mean random; 95% intervals')
    for axis in axes:axis.spines[['top','right']].set_visible(False)
    figure.suptitle('19 development videos; unreviewed labels; five training seeds')
    figure.tight_layout();save(figure,output,'matched-location-controls');plt.close(figure)
    figure,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    kinds=['max_prototype','mean_prototype','mean_linear'];names=['Max prototype','Mean prototype','Mean + linear']
    for axis,layout in zip(axes,['anatomical','uniform']):
        values=[follow['conditions'][layout][kind] for kind in kinds];x=np.arange(3)
        axis.bar(x,[v['mean']*100 for v in values],yerr=[v['std']*100 for v in values],capsize=4,
                 color=['#8a9bb3','#3f7b96','#2a9d8f'])
        for i,value in enumerate(values):axis.scatter(i+np.linspace(-.1,.1,5),np.array(list(value['by_seed'].values()))*100,color='#172337',s=18,zorder=3)
        axis.set_xticks(x,names,rotation=12);axis.set_ylim(0,100);axis.set_ylabel('Macro-F1 (%)');axis.set_title(layout)
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Classifier follow-up on the same frozen features and video frames')
    figure.tight_layout();save(figure,output,'classifier-stability');plt.close(figure)
    figure,axis=plt.subplots(figsize=(7,4.2))
    counts=[gradient['results'][kind]['mean_active_feature_tokens'] for kind in ['max','mean']]
    axis.bar(['Max pooling','Mean pooling'],counts,color=['#8a9bb3','#2a9d8f'])
    axis.set_ylim(0,50);axis.set_ylabel('Feature tokens with a nonzero margin gradient')
    axis.set_title('Identical weights; 1,500 source validation samples')
    for i,value in enumerate(counts):axis.text(i,value+.5,f'{value:.2f}',ha='center')
    axis.spines[['top','right']].set_visible(False)
    figure.text(.5,.01,'Feature gradients are not pixel-level lens annotations. Global fallback is included.',ha='center',fontsize=8)
    figure.tight_layout(rect=[0,.03,1,1]);save(figure,output,'pooling-gradients');plt.close(figure)


if __name__=='__main__':main()
