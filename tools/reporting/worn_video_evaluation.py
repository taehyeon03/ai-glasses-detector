"""Plot numeric results without publishing supplied face images or videos."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.reporting.region_proof import save


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--summary',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();data=json.loads(Path(args.summary).read_text());output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    figure,axes=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw=dict(width_ratios=[1,1.3]))
    models=list(data['models']);labels=['Initial MobileNet','DINOv2 max head','DINOv2 mean head']
    x=np.arange(3);bottom=np.zeros(3)
    for key,name,color in [('detected','Camera alarm','#2a9d8f'),('missed','Incorrect negative','#bd6757'),('abstained','Abstention','#8a9bb3')]:
        values=np.array([data['models'][m][key] for m in models]);axes[0].bar(x,values,bottom=bottom,label=name,color=color)
        for i,v in enumerate(values):
            if v:axes[0].text(i,bottom[i]+v/2,str(v),ha='center',va='center',color='white')
        bottom+=values
    axes[0].set_xticks(x,labels,rotation=12);axes[0].set_ylim(0,25);axes[0].set_ylabel('Complete two-second windows (22 total)')
    axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.2),frameon=False,fontsize=8,ncol=2)
    cases=list(next(iter(data['models'].values()))['by_video']);positions=np.arange(len(cases))
    for k,model in enumerate(models):
        values=[data['models'][model]['by_video'][c]['detected']/data['models'][model]['by_video'][c]['n_full_windows']*100 for c in cases]
        axes[1].bar(positions+(k-1)*.23,values,width=.23,label=labels[k],color=['#8a9bb3','#2a9d8f','#497f9a'][k])
    axes[1].set_xticks(positions,['Video 1','Video 2','Video 3','Video 4']);axes[1].set_ylim(0,105)
    axes[1].set_ylabel('Detection rate including abstentions (%)');axes[1].legend(frameon=False,fontsize=8)
    for axis in axes:axis.spines[['top','right']].set_visible(False)
    figure.suptitle('User-confirmed camera glasses only; EMA alpha=0.3, threshold=0.5; no false-positive evaluation')
    figure.tight_layout(rect=[0,.07,1,1]);save(figure,output,'provided-video-detection');plt.close(figure)


if __name__=='__main__':main()
