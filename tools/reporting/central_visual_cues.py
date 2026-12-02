"""Show pose-separated cue effects and the distinction between a crop and a part."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from tools.reporting.region_proof import save


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results',required=True);parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.results);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(args.config).read_text())
    evidence=json.loads((root/'pose-separated-evidence.json').read_text())['primary_frontal']['by_label']['1']['effects']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams['svg.fonttype']='none'
    figure,axes=plt.subplots(1,2,figsize=(12,4.2),sharex=True)
    for axis,model,title in zip(axes,['local_all','bridge_only'],['Existing three-crop classifier','Geometric central-crop classifier']):
        for mode,offset,color,label in [('mean',-.12,'#bd6757','Flat fill'),('blur',.12,'#327d98','Blur')]:
            for i,region in enumerate(['bridge_region','rim_region','optical_lens_region']):
                e=evidence[f'{model}/{region}/{mode}'];lo,hi=e['family_adjusted_bootstrap_interval'];mean=e['mean']
                axis.hlines(i+offset,lo,hi,color=color);axis.plot(mean,i+offset,'o',color=color,label=label if i==0 else None)
        axis.axvline(0,color='#65717c',linestyle='--',linewidth=1)
        axis.set_yticks([0,1,2],['Connecting-area candidate','Rim-area candidate','Optical-lens-area candidate'])
        axis.invert_yaxis();axis.set_title(title);axis.set_xlabel('Margin drop beyond matched controls')
        axis.legend(frameon=False,fontsize=8);axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Frontal camera-glasses examples: 10 frames from 7 videos; assistant-reviewed region candidates')
    figure.tight_layout();save(figure,output,'frontal-region-effects');plt.close(figure)
    appearance=json.loads((root/'appearance/evidence.json').read_text())['models']
    figure,axes=plt.subplots(1,2,figsize=(10,4))
    for axis,model,title in zip(axes,['local_all','bridge_only'],['Existing three-crop classifier','Geometric central-crop classifier']):
        conditions=['original','grayscale','blur','flat'];values=[appearance[model]['conditions'][c]['mean']*100 for c in conditions]
        axis.bar(np.arange(4),values,color=['#2a9d8f','#8a9bb3','#497f9a','#ba5958'])
        axis.set_xticks(np.arange(4),['Original','Grayscale','Strong blur','Flat fill']);axis.set_ylim(0,103);axis.set_ylabel('Macro-F1 (%)');axis.set_title(title)
        for i,v in enumerate(values):axis.text(i,v+1,f'{v:.2f}',ha='center',fontsize=9)
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Whole central-crop changes; mixed viewing angles; provisional development labels')
    figure.tight_layout();save(figure,output,'central-appearance-effects');plt.close(figure)
    review=Path(config['matched_video_cache'])/'review'
    metadata=json.loads((review/'metadata.json').read_text())['rows']
    prepared=json.loads((Path(config['prepared_crops'])/'metadata.json').read_text())['rows']
    figure,axes=plt.subplots(2,2,figsize=(11,7),gridspec_kw=dict(width_ratios=[2,1]))
    for row,index,label in [(0,8,'Frontal example'),(1,19,'Side example')]:
        meta=metadata[index];image=Image.open(meta['path']).convert('RGB');box=prepared[index]['crop_box']
        x0,y0,x1,y1=box;w=x1-x0;h=y1-y0
        axes[row,0].imshow(image);axes[row,0].set_xlim(max(0,x0-3*w),min(image.width,x1+3*w));axes[row,0].set_ylim(min(image.height,y1+1.3*h),max(0,y0-1.3*h))
        axes[row,0].add_patch(Rectangle((x0,y0),w,h,fill=False,edgecolor='orange',linewidth=2))
        axes[row,0].set_title(label+'; orange = geometric central crop')
        axes[row,1].imshow(Image.open(Path(config['prepared_crops'])/f'{index:02d}.png'))
        axes[row,1].set_title('Actual model input')
        for axis in axes[row]:axis.axis('off')
    figure.suptitle('A geometric crop is not an anatomical bridge label. Side views were excluded from the main cue comparison.')
    figure.tight_layout();figure.savefig(output/'private-pose-comparison.png',dpi=150);plt.close(figure)


if __name__=='__main__':main()
