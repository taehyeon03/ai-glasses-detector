"""Causal EMA over a bounded stream of predictions from one inspection target."""
from collections import deque
import math


class TemporalEMA:
    def __init__(self,threshold=.5,alpha=.3,fps=5.,window_seconds=2.,required_frames=10,max_gap=.6):
        if not 0<alpha<=1 or not 0<=threshold<=1 or fps<=0 or window_seconds<=0 or required_frames<1 or max_gap<=0:
            raise ValueError('Invalid temporal decision settings')
        self.threshold=threshold;self.alpha=alpha;self.fps=fps
        self.window_seconds=window_seconds;self.required_frames=required_frames;self.max_gap=max_gap
        self.frames=deque();self.last_time=None;self.last_box=None

    def reset(self):
        self.frames.clear();self.last_time=None;self.last_box=None

    @staticmethod
    def overlap(a,b):
        area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
        return area/union if union>0 else 0.

    def update(self,score,timestamp,box=None):
        if not math.isfinite(timestamp):raise ValueError('Invalid timestamp')
        if self.last_time is not None and timestamp<=self.last_time:raise ValueError('Frame timestamps must increase')
        if score is None:
            self.reset();return dict(ema_score=None,n_frames=0,state='abstain',reset_reason='missing_prediction')
        if not math.isfinite(score) or not 0<=score<=1:raise ValueError('Invalid score')
        reason=None
        if self.last_time is not None and timestamp-self.last_time>self.max_gap:reason='capture_gap'
        if box is not None and self.last_box is not None and self.overlap(box,self.last_box)<.2:reason='large_box_change'
        if reason:self.reset()
        self.frames.append((timestamp,float(score)))
        while self.frames and (timestamp-self.frames[0][0]>=self.window_seconds or len(self.frames)>self.required_frames):self.frames.popleft()
        value=self.frames[0][1]
        for _,p in list(self.frames)[1:]:value=self.alpha*p+(1-self.alpha)*value
        self.last_time=timestamp;self.last_box=box
        ready=len(self.frames)>=self.required_frames
        return dict(ema_score=value,n_frames=len(self.frames),state=('camera_glasses' if value>=self.threshold else 'ordinary_glasses') if ready else 'collecting',reset_reason=reason)
