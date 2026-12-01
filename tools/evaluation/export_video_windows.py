"""Export deterministic, non-overlapping two-second evaluation windows privately."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image
from camera_glasses.evaluation.video import resolve_video,stream_frames,parse_time,git_state
from camera_glasses.experiments.records import write_json,sha256
from tools.evaluation.video_dataset import load_set


def plan_windows(data,all_windows=False):
    result=[]
    for case in data['cases']:
        for index,segment in enumerate(case['segments']):
            start,end=map(parse_time,[segment['start'],segment['end']]);offset=0
            while start+offset<end:
                begin=start+offset;finish=min(begin+2,end)
                key=f"{case['id']}/s{index:02d}/w{offset//2:04d}"
                result.append(dict(inspection_id=key,case_id=case['id'],url=case['url'],segment_index=index,
                    start=begin,end=finish,label=segment['label'],view=segment.get('view','mixed'),
                    review_status=case['review']['status'],frames=[]))
                if not all_windows:break
                offset+=2
    return result


def export(data,root,all_windows=False,resolver=resolve_video,decoder=stream_frames):
    windows=plan_windows(data,all_windows);failures=[];frames=[];videos={}
    for window in windows:
        try:
            case=window['case_id']
            if case not in videos:videos[case]=resolver(window['url'])
            video=videos[case]
            for slot,(timestamp,rgb) in enumerate(decoder(video,window['start'],window['end'],5.)):
                if slot>=10:break
                rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest()
                frame_id=hashlib.sha256(f"{window['inspection_id']}:{slot}".encode()).hexdigest()[:24]
                relative=f'frames/{frame_id}.png';path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(rgb).save(path)
                row=dict(frame_id=frame_id,inspection_id=window['inspection_id'],slot=slot,
                         media_time=timestamp,path=relative,rgb_sha256=rgb_hash,file_sha256=sha256(path))
                frames.append(row);window['frames'].append(frame_id)
            window['state']='exported' if len(window['frames'])==10 else 'incomplete_frames'
        except Exception as error:
            # Signed stream URLs and request headers never enter the shared report.
            window['state']='download_failed'
            failures.append(dict(inspection_id=window['inspection_id'],error_type=type(error).__name__))
        write_json(root/'dataset.json',dict(schema_version=1,fps=5,window_seconds=2,required_frames=10,
            window_policy='nonoverlapping_all' if all_windows else 'first_window_per_segment',
            windows=windows,frames=frames,failures=failures,
            videos={k:{f:v.get(f) for f in ['video_id','format_id','width','height']} for k,v in videos.items()},
            label_status='provisional development labels; not an independent final test',
            input_hash_note='Same URLs need not yield identical pixels. Compare RGB hashes or distribute the same private export.'))
    template=[dict(frame_id=f['frame_id'],rgb_sha256=f['rgb_sha256'],camera_score=None) for f in frames]
    with (root/'prediction-template.jsonl').open('w') as stream:
        for row in template:stream.write(json.dumps(row)+'\n')
    return dict(n_windows=len(windows),n_frames=len(frames),n_failures=len(failures),
                n_complete=sum(w.get('state')=='exported' for w in windows))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--set',default='data_manifests/video/comparison_20261129.json')
    parser.add_argument('--output');parser.add_argument('--limit',type=int)
    parser.add_argument('--all-windows',action='store_true');parser.add_argument('--check',action='store_true')
    args=parser.parse_args();data=load_set(args.set)
    if args.limit is not None:
        if args.limit<1:parser.error('--limit must be positive')
        data['cases']=data['cases'][:args.limit]
    if args.check:
        print(json.dumps(dict(n_videos=len(data['cases']),n_windows=len(plan_windows(data,args.all_windows)),fps=5,window_seconds=2)));return
    if not args.output:parser.error('--output is required unless --check is used')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'config.json',dict(command=sys.argv,set_sha256=sha256(args.set),**git_state()))
    write_json(root/'status.json',dict(state='running',started_at=datetime.now(timezone.utc).isoformat()))
    result=export(data,root,args.all_windows)
    write_json(root/'status.json',dict(state='completed' if not result['n_failures'] else 'completed_with_failures',**result))
    print(json.dumps(result))


if __name__=='__main__':main()
