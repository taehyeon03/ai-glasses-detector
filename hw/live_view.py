"""Private live view. Images stay in memory; only timings and scores are logged."""
import argparse
from collections import deque
import json
from pathlib import Path
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

from hw.comparison_onnx_runtimes import ClipCropRuntime, SingleStageYoloRuntime
from hw.csi_capture import CsiCapture
from hw.daepil_runtime import DaepilRuntime
from hw.nano_runtime import NanoRuntime
from pipeline.decision import TemporalEMA, TemporalVote


PAGE = r'''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jetson 안경 검사</title><style>
body{background:#101720;color:#eef3fa;font:18px sans-serif;max-width:960px;margin:24px auto;padding:12px}
img{width:100%;border-radius:12px} pre{white-space:pre-wrap;line-height:1.6} #label{font-size:30px;color:#72ddba}
.card{background:#1b2734;border:1px solid #344557;border-radius:14px;padding:20px;margin:18px 0}
.row{display:flex;justify-content:space-between;gap:16px;margin:16px 0 8px}.track{height:24px;background:#09121c;border-radius:12px;overflow:hidden}
.fill{height:100%;width:0;transition:width .18s linear;background:#58cbb4}.ordinary{background:#81a8ff}
.muted{font-size:14px;color:#a9bacd} select{font:inherit;background:#273c50;color:white;padding:6px;border-radius:6px}
.video{position:relative}.video img{display:block}.overlay{position:absolute;left:2%;top:2%;padding:8px 12px;background:#07111ddd;color:#fff;border-radius:8px;pointer-events:none;font-size:clamp(12px,2.8vw,20px);white-space:pre-line}
</style><h1>Jetson 안경 검사</h1><div class="card"><div class="muted">현재 실행 중인 모델</div>
<p id="model">MobileNet · mobilenet-crop-s44</p><label for="model-select">모델 선택 </label><select id="model-select"><option value="mobilenet-crop-s44">MobileNet · 안경 영역</option></select><p id="model-note" class="muted">Nano에서 실행을 확인한 모델만 선택할 수 있습니다.</p><div id="engine" class="muted">실행 방식 확인 중</div></div>
<p>화면을 보는 용도입니다. 영상은 저장하지 않습니다.</p>
<div class="video"><img src="/stream.mjpg" alt="Jetson 카메라"><div id="video-score" class="overlay">판정 준비 중</div></div><p id="label">시작 중</p>
<div class="card"><div class="row"><span>AI 안경 · 촬영용 카메라가 있는 안경</span><strong id="camera-p">—</strong></div>
<div class="track" role="progressbar" aria-label="AI 안경 확률" aria-valuemin="0" aria-valuemax="100" id="camera-track"><div id="camera-bar" class="fill"></div></div>
<div class="row"><span>일반 안경</span><strong id="ordinary-p">—</strong></div>
<div class="track" role="progressbar" aria-label="일반 안경 확률" aria-valuemin="0" aria-valuemax="100" id="ordinary-track"><div id="ordinary-bar" class="fill ordinary"></div></div>
<p class="muted">두 막대는 현재 프레임의 모델 점수입니다. 실제 정답률을 뜻하지 않습니다.</p>
<p id="ema">판정: 대기 중</p><p><button id="sound">브라우저 경보음 켜기</button> <span id="sound-state" class="muted">스피커 대신 이 페이지가 "카메라 안경 의심"일 때 소리를 냅니다. 브라우저 정책 때문에 한 번 눌러야 켜집니다.</span></p></div>
<div class="card"><strong>일반 안경 검증 영상(NV) 촬영</strong>
<p class="muted">일반 안경을 쓴 사람만 촬영합니다. 모델이 받는 프레임 1,000장을 저장합니다. 저장한 프레임은 Nano 안에만 남고 Git에 올리지 않습니다.</p>
<p class="muted">MobileNet 모델에서만 시작할 수 있습니다. MobileNet은 초당 약 5장을 저장해서 약 3분 20초가 걸립니다.</p>
<p><button id="nv-start">촬영 시작 (5초 뒤, 1,000장)</button> <button id="nv-stop" disabled>중지</button></p>
<p id="nv-note" class="muted">정면, 좌우 회전, 고개 숙임, 가까이와 멀리, 조명 변화를 차례로 보여 주세요.</p></div>
<div class="card"><label for="wb">카메라 화이트밸런스 </label><select id="wb"><option value="1">자동</option><option value="5">주광</option><option value="3">형광등</option><option value="2">백열등</option></select>
<p class="muted" id="wb-note">카메라가 보내는 색을 사용합니다.</p>
<label><input id="preview-color" type="checkbox"> 화면의 자주빛 완화</label>
<p class="muted" id="preview-color-note">화면의 색만 조정합니다. 모델은 카메라 원본을 사용합니다.</p></div>
<pre id="stats"></pre><p>얼굴이 가장 크게 보이는 사람을 검사합니다. 주황색 테두리가 선택된 얼굴입니다.</p><p>정확한 거리는 측정하지 않습니다. 선택 대상은 정면을 바라봐 주세요.</p>
<script>
const names={camera_glasses:'카메라 안경 의심',ordinary_glasses:'일반 안경으로 분류',collecting:'판정 자료 수집 중',abstain:'판정 보류',starting:'시작 중',loading_model:'모델 변경 중',error:'장치 오류'};
const number=(v)=>v==null?'—':Number(v).toFixed(2);
const decisionText=(s,fresh)=>s.camera_votes!=null?'다수결: 카메라 '+(fresh?s.camera_votes:'—')+'표 / 최근 '+(s.n_frames||0)+'장 (10장 중 '+(s.required||7)+'표 이상이면 의심)':'EMA 점수: '+(fresh&&s.ema_score!=null?(100*s.ema_score).toFixed(1)+'%':'—')+' · 유효한 프레임 '+(s.n_frames||0)+'/10장';
let audio=null,soundOn=false,lastState=null;
function beep(){if(!audio)return;const t=audio.currentTime;for(const [i,f] of [[0,880],[1,660],[2,880]]){const o=audio.createOscillator(),g=audio.createGain();o.frequency.value=f;g.gain.setValueAtTime(.25,t+i*.25);g.gain.exponentialRampToValueAtTime(.001,t+i*.25+.2);o.connect(g).connect(audio.destination);o.start(t+i*.25);o.stop(t+i*.25+.22)}}
document.querySelector('#sound').addEventListener('click',()=>{try{audio=audio||new (window.AudioContext||window.webkitAudioContext)();audio.resume();soundOn=true;beep();document.querySelector('#sound-state').textContent='경보음 켜짐 · 카메라 안경 의심으로 바뀔 때 한 번 울립니다.'}catch(e){document.querySelector('#sound-state').textContent='경보음 오류: '+e}});
const video=document.querySelector('.video img');
let reconnectVideo=false;
video.addEventListener('error',()=>{reconnectVideo=true});
fetch('/models.json').then(r=>r.json()).then(models=>{const select=document.querySelector('#model-select');select.replaceChildren();for(const m of models){let option=document.createElement('option');option.value=m.key;option.textContent=m.display_name+(m.available===false?' · '+m.reason:'');option.disabled=m.available===false;select.append(option)}});
document.querySelector('#model-select').addEventListener('change',async e=>{try{let r=await fetch('/model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:e.target.value})});if(!r.ok)throw Error();document.querySelector('#model-note').textContent='모델을 변경하고 있습니다. EMA를 초기화합니다.'}catch(e){document.querySelector('#model-note').textContent='모델을 변경하지 못했습니다.'}});
document.querySelector('#wb').addEventListener('change',async e=>{try{let r=await fetch('/camera',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({wbmode:Number(e.target.value)})}); if(!r.ok)throw Error();document.querySelector('#wb-note').textContent='설정을 적용했습니다. 판정 자료를 다시 수집합니다.'}catch(e){document.querySelector('#wb-note').textContent='설정을 적용하지 못했습니다.'}});
const previewColor=document.querySelector('#preview-color');
previewColor.addEventListener('change',async()=>{try{const r=await fetch('/camera',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({preview_color:previewColor.checked})});if(!r.ok)throw Error()}catch(e){document.querySelector('#preview-color-note').textContent='화면 보정 설정을 바꾸지 못했습니다.'}});
const nvStart=document.querySelector('#nv-start'),nvStop=document.querySelector('#nv-stop'),nvNote=document.querySelector('#nv-note');
let nvCountdown=null;
async function record(body){const r=await fetch('/record',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});if(!r.ok)throw Error()}
nvStart.addEventListener('click',()=>{if(nvCountdown)return;let left=5;nvStart.disabled=true;nvStop.disabled=false;nvNote.textContent=left+'초 뒤에 촬영을 시작합니다.';
nvCountdown=setInterval(async()=>{left-=1;if(left>0){nvNote.textContent=left+'초 뒤에 촬영을 시작합니다.';return}clearInterval(nvCountdown);nvCountdown=null;
try{await record({frames:1000,purpose:'nv-ordinary-validation'});nvNote.textContent='촬영 중입니다.'}catch(e){nvNote.textContent='촬영을 시작하지 못했습니다.';nvStart.disabled=false;nvStop.disabled=true}},1000)});
nvStop.addEventListener('click',async()=>{if(nvCountdown){clearInterval(nvCountdown);nvCountdown=null;nvNote.textContent='시작 전에 취소했습니다.';nvStart.disabled=false;nvStop.disabled=true;return}
try{await record({seconds:0});nvNote.textContent='촬영을 중지했습니다. 저장된 프레임은 그대로 남습니다.'}catch(e){nvNote.textContent='중지하지 못했습니다.'}});
function nvUpdate(s){if(nvCountdown)return;const rec=s.recording;
if(rec&&rec.target){nvStart.disabled=true;nvStop.disabled=false;nvNote.textContent='촬영 중: '+rec.frames+' / '+rec.target+'장 ('+rec.folder+')';return}
nvStop.disabled=true;const ok=s.model==='mobilenet-crop-s44'&&s.state!=='loading_model'&&!rec;nvStart.disabled=!ok;
if(!ok&&s.model!=='mobilenet-crop-s44')nvNote.textContent='MobileNet 모델을 선택하면 촬영할 수 있습니다.';
else if(s.last_recording&&nvNote.textContent.startsWith('촬영 중'))nvNote.textContent='촬영을 마쳤습니다: '+s.last_recording.frames+'장 ('+s.last_recording.folder+')'}
async function poll(){try{let r=await fetch('/status.json',{cache:'no-store'});let s=await r.json();
previewColor.checked=s.preview_color===true;
nvUpdate(s);
if(s.camera_age_s==null||s.camera_age_s>2){reconnectVideo=true}
else if(reconnectVideo){reconnectVideo=false;video.src='/stream.mjpg?t='+Date.now()}
let fresh=s.prediction_age_s!==null&&s.prediction_age_s<1;
if(fresh&&soundOn&&s.state==='camera_glasses'&&lastState!=='camera_glasses')beep();
if(fresh)lastState=s.state;
document.querySelector('#label').textContent=s.state==='error'?'장치 오류':fresh?(names[s.state]||s.state):'새로운 판정 대기 중';
document.querySelector('#model').textContent=s.display_name||s.model;
document.querySelector('#model-select').value=s.requested_model||s.model;
document.querySelector('#model-select').disabled=s.state==='loading_model';
if(s.model===s.requested_model&&s.state!=='loading_model')document.querySelector('#model-note').textContent='모델을 바꾸면 판정 자료를 새로 모읍니다. DINO와 DETR는 느릴 수 있습니다.';
document.querySelector('#engine').textContent=s.engine;
const usable=fresh&&s.camera_probability!==null&&s.camera_probability!==undefined;
const overlay=document.querySelector('#video-score');
overlay.textContent=usable?('AI 안경 '+(100*s.camera_probability).toFixed(1)+'% · 일반 안경 '+(100*(1-s.camera_probability)).toFixed(1)+'%\n'+(names[s.state]||s.state)):(names[s.state]||'판정 대기 중');
if(usable&&s.selected_face_box){overlay.style.left=Math.min(65,Math.max(1,100*s.selected_face_box[0]/s.frame_width))+'%';overlay.style.top=Math.min(85,Math.max(1,100*s.selected_face_box[1]/s.frame_height-10))+'%'}else{overlay.style.left='2%';overlay.style.top='2%'}
for(let [key,value] of [['camera',usable?s.camera_probability:null],['ordinary',usable?1-s.camera_probability:null]]){
document.querySelector('#'+key+'-p').textContent=value===null?'판정 보류':(100*value).toFixed(1)+'%';
document.querySelector('#'+key+'-bar').style.width=value===null?'0%':(100*value)+'%';
let track=document.querySelector('#'+key+'-track');if(value===null)track.removeAttribute('aria-valuenow');else track.setAttribute('aria-valuenow',(100*value).toFixed(1));}
document.querySelector('#ema').textContent=decisionText(s,fresh);
document.querySelector('#stats').textContent=[
'실행 방식: '+s.engine,
'AI가 분석한 속도: 초당 '+number(s.inference_fps)+'장',
'영상 표시 속도: 초당 '+number(s.preview_fps)+'장',
'촬영 후 판정까지: '+number(s.capture_to_decision_ms)+' ms',
(['daepil-best','m6-clip-b32','m0r-mobileclip'].includes(s.model)?(s.reason==='full_frame_fallback'?'안경 박스를 찾지 못해 전체 화면으로 계산했습니다.':'검사 대상: YOLOE가 가장 높은 점수를 준 안경 영역'):s.model==='m4-yolo11n'?'검사 대상: 화면 전체 · YOLO11n이 가장 확신한 안경':'검사 대상: 가장 크게 보이는 얼굴 · 검출된 얼굴 '+(s.detected_faces||0)+'개'),
'카메라 안경 점수: '+number(s.camera_probability),
s.recording?'원본 프레임 녹화 중: '+s.recording.frames+'장 ('+s.recording.folder+')':'',
decisionText(s,true),
s.reason==='geometry_missing'?'정면 얼굴이 보이도록 카메라를 맞춰 주세요.':'',
s.reason==='multiple_faces'?'한 사람씩 검사해 주세요.':'',s.error||''
].filter(Boolean).join('\n');
}catch(e){reconnectVideo=true;document.querySelector('#label').textContent='연결 끊김'}setTimeout(poll,500)}poll();
</script></html>'''


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def preview_color_gain(frame):
    """Estimate modest BGR gains from muted midtones for display."""
    pixels = frame[::8, ::8].reshape(-1, 3).astype(np.float32)
    low, high = pixels.min(axis=1), pixels.max(axis=1)
    candidates = pixels[(low > 35) & (high < 220) & (high - low < 55)]
    if len(candidates) < len(pixels) * .15:
        return np.ones(3, dtype=np.float32)
    centers = np.median(candidates, axis=0)
    return np.clip(centers.mean() / centers, .80, 1.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--host', required=True, help='Private Tailscale IP; do not expose publicly')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--log-dir', required=True)
    parser.add_argument('--direct-trt', action='store_true')
    parser.add_argument('--decision', choices=['vote', 'ema'], default='vote',
                        help='vote: 7 of the last 10 scored frames (default); ema: alpha 0.3 EMA')
    args = parser.parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    lock = threading.Lock()
    state = dict(state='starting', model='mobilenet-crop-s44', engine='ONNX Runtime CPU',
                 frames=0, inference_fps=0., preview_fps=0.)
    if args.direct_trt:
        state['engine'] = 'TensorRT 8 FP16 (GPU)'
    media = dict(jpeg=None, count=0, stamp=None)
    times = dict(prediction=None, camera=None)
    settings = dict(version=0)
    # Opt-in recording of the exact frames that the model receives, for offline model comparison.
    # Off by default. Started only by POST /record and stopped automatically.
    # A recording stops at its time limit or, when 'target' is set, after that many saved frames.
    recording = dict(until=None, folder=None, n=0, target=None)
    state['preview_color'] = True
    models = {'mobilenet-crop-s44': dict(bundle=args.bundle, display_name='MobileNet · 안경 영역',
                                       direct_trt=args.direct_trt, detector_trt=args.direct_trt)}
    parts = Path(args.bundle).resolve().parent/'nano-parts-gate-s44'
    if (parts/'device-validation.json').is_file():
        models['parts-gate-s44'] = dict(bundle=str(parts), display_name='부위 결합 · parts-gate-s44',
                                      direct_trt=False, detector_trt=args.direct_trt)
    daepil = Path(args.bundle).resolve().parent / 'nano-daepil-test'
    pending = []
    if all((daepil / name).is_file() for name in ('mobileclip-trained.onnx', 'yoloe-26n-seg.onnx')):
        models['daepil-best'] = dict(bundle=str(daepil), display_name='대필 · YOLOE + MobileCLIP',
                                     direct_trt=False, detector_trt=False, daepil=True)
    else:
        pending.append(dict(key='daepil-best',display_name='대필 · YOLOE + MobileCLIP',available=False,reason='가중치 필요'))
    for key,folder,title in [('dino-max-s42','nano-dino-max-s42','태현 · DINOv2 최대값'),
                              ('detr-wide-roi-s42','nano-detr-wide-roi-s42','태현 · DETR 넓은 안경 영역')]:
        bundle = Path(args.bundle).resolve().parent/folder
        proof = bundle/'device-validation.json'
        if proof.is_file() and (bundle/'manifest.json').is_file():
            validated = json.loads(proof.read_text())
            manifest = json.loads((bundle/'manifest.json').read_text())
            if validated.get('model_sha256') == manifest['model_sha256']:
                models[key] = dict(bundle=str(bundle),display_name=title,
                                   direct_trt=validated.get('backend')=='trt',detector_trt=args.direct_trt)
                continue
        pending.append(dict(key=key,display_name=title,available=False,reason='Nano 측정 중'))
    # Comparison models that run without YuNet (2026-12-04). A model is offered only after its Nano benchmark
    # wrote device-validation.json with the same model hash as the bundle.
    for key,folder,title,kind in [('m4-yolo11n','nano-m4-yolo11n','M4 · YOLO11n 단일 모델','single_stage'),
                                  ('m6-clip-b32','nano-m6-clip-b32','M6 · YOLOE + CLIP B/32','clip_crop'),
                                  ('m0r-mobileclip','nano-m0r-mobileclip','M0r · YOLOE + MobileCLIP 재현','clip_crop')]:
        bundle = Path(args.bundle).resolve().parent/folder
        proof = bundle/'device-validation.json'
        if proof.is_file():
            models[key] = dict(bundle=str(bundle),display_name=title,direct_trt=False,detector_trt=False,kind=kind,
                               expected_sha256=json.loads(proof.read_text()).get('model_sha256'))
        else:
            pending.append(dict(key=key,display_name=title,available=False,reason='Nano 측정 중'))
    settings['requested_model'] = 'mobilenet-crop-s44'
    state['requested_model'] = settings['requested_model']
    camera = CsiCapture().start()

    def inference():
        try:
            runtime, active_model = None, None
            ema = TemporalVote() if args.decision == 'vote' else TemporalEMA()
            count = None
            settings_version = 0
            stamps = deque(maxlen=50)
            previous_face = None
            due = time.monotonic()
            with (log_dir / 'predictions.jsonl').open('a', buffering=1) as log:
                while not stop.is_set():
                    if stop.wait(max(0, due-time.monotonic())):
                        break
                    due = time.monotonic() + .2
                    with lock:
                        requested = settings['requested_model']
                    if runtime is None or requested != active_model:
                        with lock:
                            state.update(state='loading_model', camera_probability=None, ema_score=None, n_frames=0, camera_votes=0 if args.decision == 'vote' else None)
                        model = models[requested]
                        if runtime is not None:
                            runtime.close()
                            runtime = None
                            import gc
                            gc.collect()
                        try:
                            if model.get('daepil'):
                                runtime = DaepilRuntime(model['bundle'])
                            elif model.get('kind') == 'single_stage':
                                runtime = SingleStageYoloRuntime(model['bundle'])
                            elif model.get('kind') == 'clip_crop':
                                runtime = ClipCropRuntime(model['bundle'])
                            else:
                                runtime = NanoRuntime(model['bundle'], providers=('cpu',),
                                    direct_trt=model['direct_trt'], detector_trt=model['detector_trt'],target_policy='largest_face')
                        except Exception as exc:
                            with lock:
                                state.update(state='error',error=str(exc),camera_probability=None)
                            while not stop.is_set():
                                with lock:
                                    changed = settings['requested_model'] != requested
                                if changed or stop.wait(.1):
                                    break
                            continue
                        if model.get('expected_sha256') and runtime.info['model_sha256'] != model['expected_sha256']:
                            runtime.close()
                            runtime = None
                            with lock:
                                state.update(state='error',error='모델 파일이 Nano 측정 때와 다릅니다.',camera_probability=None)
                            while not stop.is_set():
                                with lock:
                                    changed = settings['requested_model'] != requested
                                if changed or stop.wait(.1):
                                    break
                            continue
                        active_model = requested
                        (log_dir / ('environment-'+requested+'.json')).write_text(json.dumps(runtime.info, indent=2))
                        ema.reset()
                        previous_face = None
                        stamps.clear()
                        engine = 'TensorRT 8 FP16 (GPU)' if model['direct_trt'] else 'ONNX Runtime CPU · 얼굴 검출은 GPU'
                        if model.get('daepil') or model.get('kind') == 'clip_crop':
                            engine = 'ONNX Runtime CPU · YOLOE 안경 검출'
                        if model.get('kind') == 'single_stage':
                            engine = 'ONNX Runtime CPU · YOLO11n 단일 모델'
                        with lock:
                            for key in ('frame', 'reason', 'pipeline_ms', 'capture_to_decision_ms',
                                        'selected_face_box', 'estimated_glasses_box', 'detected_faces'):
                                state.pop(key, None)
                            times['prediction'] = None
                            state['inference_fps'] = 0.
                            state.update(model=requested, display_name=model['display_name'], engine=engine, state='collecting')
                    try:
                        frame, stamp, count = camera.latest(newer_than=count, timeout=2)
                    except RuntimeError as exc:
                        ema.reset()
                        with lock:
                            state.update(state='error', error=str(exc), camera_probability=None, ema_score=None, n_frames=0, camera_votes=0 if args.decision == 'vote' else None)
                        if camera.error:
                            raise
                        continue
                    with lock:
                        if settings['version'] != settings_version:
                            ema.reset()
                            settings_version = settings['version']
                    if not stamps:
                        import cProfile
                        profile = cProfile.Profile()
                        profile.enable()
                    result = runtime.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    current_face = result.get('selected_face_box')
                    target_changed = current_face is not None and previous_face is not None and TemporalEMA.overlap(current_face, previous_face) < .2
                    if target_changed:
                        ema.reset()
                    previous_face = current_face
                    if not stamps:
                        profile.disable()
                        import pstats
                        with (log_dir / 'startup-profile.txt').open('w') as report:
                            pstats.Stats(profile, stream=report).sort_stats('cumulative').print_stats(20)
                    decision = ema.update(result.get('camera_probability'), stamp, result.get('estimated_glasses_box'))
                    if target_changed:
                        decision['reset_reason'] = 'target_changed'
                    done = time.monotonic()
                    stamps.append(done)
                    fps = (len(stamps)-1)/(stamps[-1]-stamps[0]) if len(stamps)>1 else 0.
                    record = dict(result, **decision)
                    record.update(capture_to_decision_ms=round((done-stamp)*1000, 2),
                                  inference_fps=round(fps, 2), frame=count, timestamp=time.time(),
                                  model=active_model, model_sha256=runtime.info['model_sha256'],
                                  frame_width=frame.shape[1], frame_height=frame.shape[0])
                    with lock:
                        if settings['requested_model'] != active_model:
                            continue
                        state.pop('error', None)
                        for key in ('preprocessing_ms', 'inference_ms', 'geometry_confidence', 'estimated_glasses_box', 'selected_face_box', 'detected_faces'):
                            state.pop(key, None)
                        state.update(record)
                        state['frames'] += 1
                        times['prediction'] = done
                    log.write(json.dumps(record)+'\n')
                    with lock:
                        folder = recording['folder'] if recording['until'] and time.monotonic() < recording['until'] else None
                        if recording['until'] and folder is None:
                            recording.update(until=None)
                            state['recording'] = None
                    if folder is not None:
                        name = '{:06d}.png'.format(count)
                        cv2.imwrite(str(folder / name), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        with (folder / 'frames.jsonl').open('a') as raw_log:
                            raw_log.write(json.dumps(dict(file=name, capture_monotonic=stamp, model=active_model,
                                camera_probability=record.get('camera_probability'), reason=record.get('reason'),
                                state=record.get('state'), estimated_glasses_box=record.get('estimated_glasses_box'),
                                selected_face_box=record.get('selected_face_box')))+'\n')
                        with lock:
                            recording['n'] += 1
                            state['recording'] = dict(folder=folder.name, frames=recording['n'], target=recording['target'])
                            if recording['target'] and recording['n'] >= recording['target']:
                                recording.update(until=None, target=None)
                                state['recording'] = None
                                state['last_recording'] = dict(folder=folder.name, frames=recording['n'])
        except Exception as exc:
            with lock:
                state.update(state='error', error=str(exc))
            print('INFERENCE ERROR: '+str(exc), flush=True)

    def preview():
        count = None
        stamps = deque(maxlen=50)
        gain = None
        color_lut = None
        color_sample_at = 0.
        try:
            while not stop.is_set():
                try:
                    frame, stamp, count = camera.latest(newer_than=count, timeout=2)
                except RuntimeError as exc:
                    with lock:
                        state.update(state='error', error=str(exc))
                    if camera.error:
                        raise
                    continue
                with lock:
                    prediction = dict(state)
                    prediction_stamp = times['prediction']
                if prediction['preview_color']:
                    now = time.monotonic()
                    if color_lut is None or now - color_sample_at >= 1:
                        estimate = preview_color_gain(frame)
                        gain = estimate if gain is None else .8 * gain + .2 * estimate
                        levels = np.arange(256, dtype=np.float32)[:, None, None]
                        color_lut = np.clip(np.rint(levels * gain), 0, 255).astype(np.uint8)
                        color_sample_at = now
                    canvas = cv2.LUT(frame, color_lut)
                else:
                    canvas = frame.copy()
                    gain, color_lut = None, None
                fresh = prediction_stamp is not None and time.monotonic()-prediction_stamp < 1
                if fresh and prediction.get('selected_face_box'):
                    x0,y0,x1,y1 = [int(v) for v in prediction['selected_face_box']]
                    cv2.rectangle(canvas, (x0,y0), (x1,y1), (0,170,255), 2)
                if fresh and prediction.get('camera_probability') is not None and prediction.get('estimated_glasses_box'):
                    x0,y0,x1,y1 = [int(round(v)) for v in prediction['estimated_glasses_box']]
                    cv2.rectangle(canvas, (x0,y0), (x1,y1), (0,230,160), 2)
                ok, jpeg = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                now = time.monotonic()
                stamps.append(now)
                with lock:
                    media.update(jpeg=jpeg.tobytes(), count=count, stamp=stamp)
                    times['camera'] = stamp
                    state['preview_fps'] = round((len(stamps)-1)/(stamps[-1]-stamps[0]), 2) if len(stamps)>1 else 0.
        except Exception as exc:
            print('PREVIEW ERROR: '+str(exc), flush=True)
            with lock:
                state.update(state='error', error=str(exc))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path not in ('/camera', '/model', '/record'):
                self.send_error(404)
                return
            if self.headers.get('Origin') not in (None, 'http://{}:{}'.format(args.host, args.port)):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 100:
                    raise ValueError('Invalid request length')
                request = json.loads(self.rfile.read(size))
                if self.path == '/record':
                    # {'seconds': s} records for s seconds (0 stops).
                    # {'frames': n, 'purpose': 'nv-ordinary-validation'} records n frames, at most 900 seconds.
                    if set(request) == {'seconds'}:
                        seconds, target, purpose = request['seconds'], None, None
                        if type(seconds) is not int or not 0 <= seconds <= 600:
                            raise ValueError('Invalid recording length')
                    elif set(request) == {'frames', 'purpose'}:
                        seconds, target, purpose = 900, request['frames'], request['purpose']
                        if type(target) is not int or not 1 <= target <= 2000 or purpose not in ('nv-ordinary-validation',):
                            raise ValueError('Invalid recording request')
                    else:
                        raise ValueError('Invalid recording request')
                    with lock:
                        if seconds == 0:
                            recording.update(until=None, target=None)
                            state['recording'] = None
                        else:
                            folder = log_dir / 'recordings' / (((purpose + '-') if purpose else '') + time.strftime('%Y%m%d-%H%M%S'))
                            folder.mkdir(parents=True, exist_ok=False)
                            (folder / 'recording.json').write_text(json.dumps(dict(
                                purpose=purpose, target_frames=target, max_seconds=seconds, model=state.get('model'),
                                started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                note='frames are the exact frames that the model received; private data, not for Git'), indent=2) + '\n')
                            recording.update(until=time.monotonic() + seconds, folder=folder, n=0, target=target)
                            state['recording'] = dict(folder=folder.name, frames=0, target=target)
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path == '/camera' and set(request) == {'preview_color'}:
                    if type(request['preview_color']) is not bool:
                        raise ValueError('Invalid preview color setting')
                    with lock:
                        state['preview_color'] = request['preview_color']
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path == '/model':
                    key = request['model']
                    if key not in models:
                        raise ValueError('Model is not installed')
                else:
                    camera.set_white_balance(request['wbmode'])
                with lock:
                    settings['version'] += 1
                    if self.path == '/model':
                        settings['requested_model'] = key
                        state['requested_model'] = key
                    state.update(state='loading_model' if self.path == '/model' else 'collecting', camera_probability=None, ema_score=None, n_frames=0, camera_votes=0 if args.decision == 'vote' else None)
                self.send_response(204)
                self.end_headers()
            except (ValueError, KeyError, TypeError, OSError):
                self.send_error(400)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/stream.mjpg':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                previous = None
                try:
                    while not stop.is_set():
                        with lock:
                            image, count, stamp = media['jpeg'], media['count'], media['stamp']
                        if stamp is None or time.monotonic()-stamp > 2:
                            if stop.wait(.05):
                                break
                            continue
                        if image is not None and previous != count:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(image)).encode()+b'\r\n\r\n'+image+b'\r\n')
                            previous = count
                        stop.wait(.02)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if path == '/models.json':
                payload, kind = json.dumps(pending+[dict(key=key,display_name=m['display_name'],available=True) for key,m in models.items()],ensure_ascii=False).encode(), 'application/json'
            elif path == '/status.json':
                with lock:
                    value = dict(state)
                    value['prediction_age_s'] = round(time.monotonic()-times['prediction'], 2) if times['prediction'] else None
                    value['camera_age_s'] = round(time.monotonic()-times['camera'], 2) if times['camera'] else None
                payload, kind = json.dumps(value).encode(), 'application/json'
            elif path == '/':
                payload, kind = PAGE.encode(), 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    server = Server((args.host, args.port), Handler)
    for target in (inference, preview):
        threading.Thread(target=target, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    server.timeout = .5
    print('Live view: http://{}:{}'.format(args.host, args.port), flush=True)
    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        stop.set()
        camera.close()
        server.server_close()


if __name__ == '__main__':
    main()
