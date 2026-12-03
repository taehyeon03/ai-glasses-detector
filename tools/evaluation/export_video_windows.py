"""Export deterministic, non-overlapping two-second evaluation windows privately."""
import argparse
import hashlib
import json
import sys
import subprocess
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
                result.append(dict(inspection_id=key,case_id=case['id'],url=case.get('url','local://'+case['id']),segment_index=index,
                    source_sha256=case.get('source_sha256'),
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
            videos={k:{f:v.get(f) for f in ['video_id','format_id','width','height','encoded_width','encoded_height','rotation_degrees']} for k,v in videos.items()},
            label_status='provisional development labels; not an independent final test',
            input_hash_note='Same URLs need not yield identical pixels. Compare RGB hashes or distribute the same private export.'))
    template=[dict(frame_id=f['frame_id'],rgb_sha256=f['rgb_sha256'],camera_score=None) for f in frames]
    with (root/'prediction-template.jsonl').open('w') as stream:
        for row in template:stream.write(json.dumps(row)+'\n')
    return dict(n_windows=len(windows),n_frames=len(frames),n_failures=len(failures),
                n_complete=sum(w.get('state')=='exported' for w in windows))



def load_local_sources(path):
    source=Path(path).resolve()
    values=json.loads(source.read_text())
    result={}
    for case,entry in values.items():
        entry=dict(entry)
        location=Path(entry['path']).expanduser()
        if not location.is_absolute():location=source.parent/location
        result[case]=dict(entry,path=str(location.resolve()))
    return result


def validate_local_set(data):
    seen=set()
    for case in data.get('cases',[]):
        if not case.get('id') or case['id'] in seen:raise ValueError('Local case IDs must be unique')
        seen.add(case['id'])
        case.setdefault('review',dict(status='pending_human_review'))
        for segment in case['segments']:
            if segment['label'] not in {'ordinary_glasses','camera_glasses','no_glasses','unknown'}:raise ValueError('Invalid local label')
            if parse_time(segment['end'])<=parse_time(segment['start']):raise ValueError('Invalid segment interval')
    if not seen:raise ValueError('No local video cases')
    return data


def local_resolver(data,sources):
    entries={case.get('url','local://'+case['id']):sources.get(case['id']) for case in data['cases']}
    def resolve(url):
        entry=entries[url]
        if entry is None:raise ValueError('No local source for this case; online fallback is disabled')
        path=Path(entry['path'])
        if not path.is_file():raise FileNotFoundError(path)
        output=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height:stream_side_data=rotation:stream_tags=rotate','-of','json',str(path)],text=True)
        stream=json.loads(output)['streams'][0]
        rotation=float(next((item['rotation'] for item in stream.get('side_data_list',[]) if 'rotation' in item),stream.get('tags',{}).get('rotate',0)))
        width,height=stream['width'],stream['height']
        if round(rotation)%180==90:width,height=height,width
        return dict(stream_url=str(path),http_headers={},width=width,height=height,
            encoded_width=stream['width'],encoded_height=stream['height'],rotation_degrees=rotation,
            video_id=path.name,format_id='local-file',file_sha256=sha256(path))
    return resolve


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--set',default='data_manifests/video/comparison_20261129.json')
    parser.add_argument('--output');parser.add_argument('--limit',type=int)
    parser.add_argument('--all-windows',action='store_true');parser.add_argument('--check',action='store_true')
    parser.add_argument('--local-sources',help='JSON mapping of case IDs to locally obtained original files; disables all online fetching')
    args=parser.parse_args()
    sources=load_local_sources(args.local_sources) if args.local_sources else None
    data=validate_local_set(json.loads(Path(args.set).read_text())) if sources is not None else load_set(args.set)
    if args.limit is not None:
        if args.limit<1:parser.error('--limit must be positive')
        data['cases']=data['cases'][:args.limit]
    if args.check:
        print(json.dumps(dict(n_videos=len(data['cases']),n_windows=len(plan_windows(data,args.all_windows)),fps=5,window_seconds=2)));return
    if not args.output:parser.error('--output is required unless --check is used')
    from camera_glasses.data.source_permissions import assert_source,REGISTRY
    for case in data['cases']:assert_source(case)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'config.json',dict(command=sys.argv,set_sha256=sha256(args.set),**git_state(),
        input_mode='local_files' if sources is not None else 'youtube_stream',
        source_declarations={k:{f:v.get(f) for f in ['permission_basis','rights_holder','redistribution_allowed']} for k,v in (sources or {}).items()},
        rights_status='Recorded permission registry checked; user declarations remain declarations',
        permission_registry_sha256=sha256(REGISTRY),
        local_input_sha256={k:sha256(v['path']) for k,v in (sources or {}).items() if Path(v['path']).is_file()}))
    write_json(root/'status.json',dict(state='running',started_at=datetime.now(timezone.utc).isoformat()))
    result=export(data,root,args.all_windows,resolver=local_resolver(data,sources)) if sources is not None else export(data,root,args.all_windows)
    write_json(root/'status.json',dict(state='completed' if not result['n_failures'] else 'completed_with_failures',**result))
    print(json.dumps(result))


if __name__=='__main__':main()
