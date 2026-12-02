"""Render training records and verify final DETR classification metrics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from camera_glasses.experiments.records import metrics,sha256,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);args=parser.parse_args()
    root=Path(args.run);summary=json.loads((root/'summary.json').read_text());config=json.loads((root/'config.json').read_text())
    rows=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
    validation=[r for r in rows if r['split']=='validation']
    best=max(validation,key=lambda r:(r['macro_f1'],-r['false_positive_rate'],-r['loss']))
    if best['epoch']!=summary['best_epoch']:raise ValueError('Checkpoint selection changed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.fonttype']='none'
    checks={}
    for split,n in [('train',7000),('validation',1500),('test',1500)]:
        predictions=[json.loads(line) for line in (root/f'{split}-predictions.jsonl').read_text().splitlines()]
        if len(predictions)!=n or len({r['sample_id'] for r in predictions})!=n:raise ValueError('Final split coverage changed')
        measured=metrics([r['truth'] for r in predictions],[r['prediction'] for r in predictions],summary['final'][split]['loss'])
        for key in ['confusion_matrix','macro_f1','accuracy','false_positive_rate','camera_recall']:
            if measured[key]!=summary['final'][split][key]:raise ValueError('Final metric mismatch')
        checks[split]=dict(n=n,prediction_sha256=sha256(root/f'{split}-predictions.jsonl'),metrics_recomputed=True)
        fig,axis=plt.subplots(figsize=(4.5,4))
        cm=measured['confusion_matrix'];axis.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):axis.text(j,i,str(cm[i][j]),ha='center',va='center')
        axis.set_xticks([0,1],['ordinary','camera']);axis.set_yticks([0,1],['ordinary','camera']);axis.set_xlabel('Predicted');axis.set_ylabel('True');axis.set_title(f'DETR: {split}')
        fig.tight_layout();fig.savefig(root/f'{split}-confusion.png',dpi=150);fig.savefig(root/f'{split}-confusion.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for split in ['train','validation']:
        data=[r for r in rows if r['split']==split]
        for axis,metric in zip(axes,['loss','accuracy','macro_f1']):
            axis.plot([r['epoch'] for r in data],[r[metric] for r in data],label=split);axis.set_title(metric);axis.set_xlabel('Epoch')
    axes[0].legend();fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=150);fig.savefig(root/'learning-curves.svg');plt.close(fig)
    for p in root.glob('*.svg'):p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    (root/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    write_json(root/'verification.json',dict(final_metrics=checks,selection_verified=True,test_used_for_selection=False,weak_box_metrics_are_not_human_detection_accuracy=True,single_seed=config['seed']))
    print(json.dumps(dict(best_epoch=summary['best_epoch'],test=summary['final']['test'])))


if __name__=='__main__':main()
