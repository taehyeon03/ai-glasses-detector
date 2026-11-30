"""Plot the failed coverage hypothesis alongside its follow-up controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.reporting.region_proof import save


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.results);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    first=json.loads((root/'first_stage/video/evidence.json').read_text())
    follow=json.loads((root/'follow_up/video/evidence.json').read_text())
    coverage=json.loads((root/'candidate_coverage.json').read_text())['summary']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    policies=['local_all','context_edges','context_all','context_only','edges_only','bridge_only']
    labels=['Three details','Overview + edges','Overview + all details','Overview only','Edges only','Bridge only']
    values={**first['conditions'],**follow['conditions']}
    figure,axes=plt.subplots(1,2,figsize=(12,4.8))
    y=np.arange(len(policies));means=np.array([values[p]['mean'] for p in policies])*100
    std=np.array([values[p]['std'] for p in policies])*100
    axes[0].barh(y,means,xerr=std,capsize=3,color=['#2a9d8f','#ba5958','#8a9bb3','#8a9bb3','#8a9bb3','#6c83ad'])
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis();axes[0].set_xlim(0,105)
    for i,v in enumerate(means):axes[0].text(v+std[i]+1,i,f'{v:.2f}',va='center',fontsize=9)
    axes[0].set_xlabel('Macro-F1 (%); error bars = seed standard deviation')
    axes[0].set_title('19 development videos; 72 shared binary decisions')
    selected=['local_all','context_edges','bridge_only']
    counts=[coverage[p]['n_fully_included'] for p in selected]
    axes[1].bar(np.arange(3),counts,color=['#2a9d8f','#ba5958','#6c83ad'])
    axes[1].set_xticks(np.arange(3),['Three details','Overview + edges','Bridge only'])
    axes[1].set_ylim(0,38);axes[1].set_ylabel('Marked candidate boxes with >=95% coverage')
    for i,count in enumerate(counts):axes[1].text(i,count+.5,f'{count}/35',ha='center')
    axes[1].set_title('20 review frames; component identities unconfirmed')
    for axis in axes:axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Including more marked components did not improve development F1')
    figure.tight_layout();save(figure,output,'coverage-versus-classification');plt.close(figure)


if __name__=='__main__':main()
