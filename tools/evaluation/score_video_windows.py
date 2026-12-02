"""Score model-independent predictions with the same causal EMA protocol."""
import argparse
import json
import math
import sys
from pathlib import Path
from camera_glasses.evaluation.temporal_decision import TemporalEMA
from camera_glasses.experiments.records import metrics,write_json,sha256
from camera_glasses.evaluation.video import git_state


def score_dataset(data,predictions,alpha=.3,threshold=.5):
    if (data.get('fps'),data.get('window_seconds'),data.get('required_frames'))!=(5,2,10):raise ValueError('Expected the shared 5-fps, two-second protocol')
    frames={f['frame_id']:f for f in data['frames']};scores={}
    for row in predictions:
        key=row['frame_id']
        if key in scores:raise ValueError('Duplicate prediction frame ID')
        if key not in frames:raise ValueError('Unknown prediction frame ID')
        if row.get('rgb_sha256')!=frames[key]['rgb_sha256']:raise ValueError('Prediction RGB hash does not match dataset')
        p=row['camera_score']
        if p is not None and (not math.isfinite(p) or not 0<=p<=1):raise ValueError('Invalid score')
        scores[key]=p
    outcomes=[]
    for window in data['windows']:
        ema=TemporalEMA(alpha=alpha,threshold=threshold);last=None;valid=0
        for slot,key in enumerate(window['frames']):
            row=frames[key]
            if abs(row['media_time']-(window['start']+slot/5))>1e-6:raise ValueError('Frame timestamps do not match 5 fps')
            p=scores.get(key);valid+=p is not None
            last=ema.update(p,row['media_time'])
        complete=window.get('state')=='exported' and len(window['frames'])==10 and valid==10 and last['n_frames']==10
        prediction=last['state'] if complete else 'abstain'
        outcomes.append(dict(inspection_id=window['inspection_id'],case_id=window['case_id'],label=window['label'],
            view=window['view'],review_status=window['review_status'],prediction=prediction,
            ema_score=last['ema_score'] if last else None,n_expected=10,n_exported=len(window['frames']),n_scored=valid))
    binary=[r for r in outcomes if r['label'] in {'ordinary_glasses','camera_glasses'}]
    decided=[r for r in binary if r['prediction']!='abstain']
    positive=[r for r in binary if r['label']=='camera_glasses'];negative=[r for r in binary if r['label']=='ordinary_glasses']
    loss=sum(-math.log(max(1e-12,min(1-1e-12,r['ema_score'] if r['label']=='camera_glasses' else 1-r['ema_score']))) for r in decided)/len(decided) if decided else None
    cm=[[sum(r['label']==label and r['prediction']==pred for r in binary) for pred in ['ordinary_glasses','camera_glasses','abstain']] for label in ['ordinary_glasses','camera_glasses']]
    result=dict(outcomes=outcomes,n_windows=len(outcomes),n_binary=len(binary),n_decided=len(decided),
        n_abstained=sum(r['prediction']=='abstain' for r in binary),
        decided_metrics=metrics([int(r['label']=='camera_glasses') for r in decided],[int(r['prediction']=='camera_glasses') for r in decided],loss) if decided else None,
        confusion_with_abstentions=cm,confusion_rows=['ordinary_glasses','camera_glasses'],
        confusion_columns=['ordinary_glasses','camera_glasses','abstain'],
        camera_recall_including_abstentions=sum(r['prediction']=='camera_glasses' for r in positive)/len(positive) if positive else None,
        ordinary_false_alarm_rate=sum(r['prediction']=='camera_glasses' for r in negative)/len(negative) if negative else None,
        no_glasses_false_alarms=sum(r['label']=='no_glasses' and r['prediction']=='camera_glasses' for r in outcomes),
        alpha=alpha,threshold=threshold,threshold_status='user-supplied; must be selected on development data before final evaluation',
        fps=5,window_seconds=2,required_frames=10,
        timing_scope='Offline media timestamps only; this does not measure a two-second wall-clock deadline or Nano speed',
        labels=data['label_status'],aggregation_unit='inspection window; windows from the same video are correlated')
    result['binary_class_support_complete']={r['label'] for r in binary}=={'ordinary_glasses','camera_glasses'}
    decided_classes={r['label'] for r in decided}
    result['decided_class_support_complete']=decided_classes=={'ordinary_glasses','camera_glasses'}
    if not result['decided_class_support_complete'] and result['decided_metrics'] is not None:
        result['decided_metrics']['macro_f1']=None
        if 'ordinary_glasses' not in decided_classes:result['decided_metrics']['false_positive_rate']=None
        if 'camera_glasses' not in decided_classes:result['decided_metrics']['camera_recall']=None
        result['binary_f1_note']='Not estimated: both camera and ordinary source classes are required.'
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);parser.add_argument('--predictions',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--alpha',type=float,default=.3);parser.add_argument('--threshold',type=float,default=.5)
    args=parser.parse_args();TemporalEMA(alpha=args.alpha,threshold=args.threshold)
    data=json.loads(Path(args.dataset).read_text());predictions=[json.loads(l) for l in Path(args.predictions).read_text().splitlines() if l.strip()]
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    metadata_path=Path(args.predictions).with_suffix('.metadata.json')
    predictor=json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if predictor and predictor.get('dataset_sha256')!=sha256(args.dataset):raise ValueError('Predictor used a different dataset')
    write_json(root/'config.json',dict(command=sys.argv,dataset_sha256=sha256(args.dataset),predictions_sha256=sha256(args.predictions),predictor=predictor,**git_state()))
    result=score_dataset(data,predictions,args.alpha,args.threshold);write_json(root/'report.json',result)
    m=result['decided_metrics'];f1=f"{m['macro_f1']:.4f}" if m and m['macro_f1'] is not None else 'not measured'
    (root/'report.md').write_text(f"# EMA로 평가한 개발 영상\n\n판정한 이진 검사: {result['n_decided']}/{result['n_binary']}\n\n판정한 검사만의 macro-F1: {f1}\n\n판정 보류: {result['n_abstained']}\n\n이 결과는 오프라인 영상 시각을 사용합니다. 실제 장치의 2초 처리 성능이 아닙니다.\n")
    write_json(root/'status.json',dict(state='completed'))
    print(json.dumps(dict(n_windows=result['n_windows'],n_decided=result['n_decided'],n_abstained=result['n_abstained'],macro_f1=m['macro_f1'] if m else None)))


if __name__=='__main__':main()
