"""Record strict two-second inspections without treating abstentions as successes."""
from datetime import datetime,timezone
import uuid
import math
from camera_glasses.evaluation.temporal_decision import TemporalEMA
from camera_glasses.experiments.records import append_jsonl,write_json,metrics


class EMARecorder:
    def __init__(self,output,manifest,alpha=.3):
        self.output=output;self.manifest=manifest;self.alpha=alpha
        self.active=None;self.records=[];self.last_result=None

    def start(self,label,domain,person,now):
        if self.active is not None:raise ValueError('Inspection is already active')
        if label not in {'ordinary_glasses','camera_glasses','no_glasses'}:raise ValueError('Unknown label')
        if label=='camera_glasses' and domain!='screen_recapture':raise ValueError('Physical camera glasses have not been acquired')
        self.active=dict(inspection_id=uuid.uuid4().hex[:12],label=label,domain=domain,person_group_id=person,
                         started_at=now,deadline=now+2.,accepted=0,late_results=0,invalid_results=0,last_decision=None)
        self.filter=TemporalEMA(threshold=self.manifest['threshold'],alpha=self.alpha)

    def observe(self,prediction,now):
        if self.active is None:return False
        a=self.active;received=prediction['frame_received_at'];completed=prediction['inference_completed_at']
        if received<a['started_at']:return False
        accepted=received<a['deadline'] and completed<=a['deadline'] and now<=a['deadline']
        if accepted:
            decision=self.filter.update(prediction.get('camera_probability'),received,prediction.get('estimated_glasses_box'))
            a['accepted']+=1;a['invalid_results']+=prediction.get('camera_probability') is None
            a['last_decision']=decision
        else:
            a['late_results']+=1;decision=None
        self.output.mkdir(parents=True,exist_ok=True)
        append_jsonl(self.output/'ema-frames.jsonl',dict(inspection_id=a['inspection_id'],label=a['label'],domain=a['domain'],
            frame_received_after_start=received-a['started_at'],inference_completed_after_start=completed-a['started_at'],
            displayed_after_start=now-a['started_at'],within_deadline=accepted,raw_score=prediction.get('camera_probability'),
            reason=prediction.get('reason'),temporal=decision))
        if accepted and decision['state'] in {'ordinary_glasses','camera_glasses'}:
            self.finish(now,allow_early=True);return True
        if now>=a['deadline']:self.finish(now);return True
        return False

    def finish(self,now,cancelled=False,allow_early=False):
        if self.active is None:return None
        if now<self.active['deadline'] and not cancelled and not allow_early:return None
        a=self.active;decision=a.pop('last_decision');ready=decision is not None and decision['state'] in {'ordinary_glasses','camera_glasses'}
        verdict=decision['state'] if ready and not cancelled else 'abstain'
        outcome=dict(**a,n_ema_frames=decision['n_frames'] if decision else 0,decision=verdict,ema_score=decision['ema_score'] if decision else None,
            outcome='cancelled' if cancelled else 'completed' if verdict!='abstain' else 'insufficient_timely_frames',
            reported_after_start=now-a['started_at'],alpha=self.alpha,threshold=self.manifest['threshold'],target_fps=5,
            required_frames=10,window_seconds=2.,images_saved=False)
        self.output.mkdir(parents=True,exist_ok=True)
        append_jsonl(self.output/'ema-inspections.jsonl',outcome)
        self.records.append(outcome);self.active=None;self.last_result=outcome;self.flush();return outcome

    def flush(self):
        groups={}
        for domain in {r['domain'] for r in self.records}:
            rows=[r for r in self.records if r['domain']==domain]
            binary=[r for r in rows if r['label'] in {'ordinary_glasses','camera_glasses'}]
            decided=[r for r in binary if r['decision']!='abstain']
            positives=[r for r in binary if r['label']=='camera_glasses']
            negatives=[r for r in binary if r['label']=='ordinary_glasses']
            loss=sum(-math.log(max(1e-12,min(1-1e-12,r['ema_score'] if r['label']=='camera_glasses' else 1-r['ema_score']))) for r in decided)/len(decided) if decided else None
            values=metrics([int(r['label']=='camera_glasses') for r in decided],[int(r['decision']=='camera_glasses') for r in decided],loss) if decided else None
            groups[domain]=dict(n_inspections=len(rows),n_binary=len(binary),n_decided=len(decided),
                n_abstained=sum(r['decision']=='abstain' for r in rows),decided_metrics=values,
                deadline_camera_recall=sum(r['decision']=='camera_glasses' for r in positives)/len(positives) if positives else None,
                ordinary_false_alarm_rate=sum(r['decision']=='camera_glasses' for r in negatives)/len(negatives) if negatives else None,
                n_negative=len(negatives),false_positive_rate=sum(r['decision']=='camera_glasses' for r in negatives)/len(negatives) if negatives else None,
                no_glasses_false_alarm_rate=sum(r['decision']=='camera_glasses' for r in rows if r['label']=='no_glasses')/sum(r['label']=='no_glasses' for r in rows) if any(r['label']=='no_glasses' for r in rows) else None)
        if self.records:write_json(self.output/'ema-summary.json',dict(domains=groups,created_at=datetime.now(timezone.utc).isoformat(),
            model_sha256=self.manifest['model_sha256'],alpha=self.alpha,threshold=self.manifest['threshold'],
            threshold_source='Existing bundle threshold; EMA threshold has not been calibrated',
            score_is_calibrated_probability=False,target_fps=5,window_seconds=2.,required_frames=10,
            timing_scope='Inspection button to receiving result in UI; includes read/inference/UI, excludes sensor exposure and upstream buffers',
            subject_tracking='Large box changes reset EMA; this is not identity tracking',jetson_validation='pending'))
        return groups
