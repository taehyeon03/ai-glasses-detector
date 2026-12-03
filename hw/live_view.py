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

from hw.csi_capture import CsiCapture
from hw.nano_runtime import NanoRuntime
from pipeline.decision import TemporalEMA


PAGE = r'''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jetson 안경 검사</title><style>
body{background:#101720;color:#eef3fa;font:18px sans-serif;max-width:960px;margin:24px auto;padding:12px}
img{width:100%;border-radius:12px} pre{white-space:pre-wrap;line-height:1.6} #label{font-size:30px;color:#72ddba}
.card{background:#1b2734;border:1px solid #344557;border-radius:14px;padding:20px;margin:18px 0}
.row{display:flex;justify-content:space-between;gap:16px;margin:16px 0 8px}.track{height:24px;background:#09121c;border-radius:12px;overflow:hidden}
.fill{height:100%;width:0;transition:width .18s linear;background:#58cbb4}.ordinary{background:#81a8ff}
.muted{font-size:14px;color:#a9bacd} select{font:inherit;background:#273c50;color:white;padding:6px;border-radius:6px}
</style><h1>Jetson 안경 검사</h1><div class="card"><div class="muted">현재 실행 중인 모델</div>
<p id="model">MobileNet · mobilenet-crop-s44</p><div id="engine" class="muted">실행 방식 확인 중</div></div>
<p>화면을 보는 용도입니다. 영상은 저장하지 않습니다.</p>
<img src="/stream.mjpg" alt="Jetson 카메라"><p id="label">시작 중</p>
<div class="card"><div class="row"><span>AI 안경 · 촬영용 카메라가 있는 안경</span><strong id="camera-p">—</strong></div>
<div class="track" role="progressbar" aria-label="AI 안경 확률" aria-valuemin="0" aria-valuemax="100" id="camera-track"><div id="camera-bar" class="fill"></div></div>
<div class="row"><span>일반 안경</span><strong id="ordinary-p">—</strong></div>
<div class="track" role="progressbar" aria-label="일반 안경 확률" aria-valuemin="0" aria-valuemax="100" id="ordinary-track"><div id="ordinary-bar" class="fill ordinary"></div></div>
<p class="muted">두 막대는 현재 프레임의 모델 점수입니다. 실제 정답률을 뜻하지 않습니다.</p>
<p id="ema">EMA 판정: 대기 중</p></div>
<div class="card"><label for="wb">카메라 화이트밸런스 </label><select id="wb"><option value="1">자동</option><option value="5">주광</option><option value="3">형광등</option><option value="2">백열등</option></select>
<p class="muted" id="wb-note">카메라가 보내는 색을 사용합니다.</p></div>
<pre id="stats"></pre><p>정면에서 한 사람씩 검사하세요. 안경이 없거나 옆면인 장면은 검증하지 않았습니다.</p>
<script>
const names={camera_glasses:'카메라 안경 의심',ordinary_glasses:'일반 안경으로 분류',collecting:'판정 자료 수집 중',abstain:'판정 보류',starting:'시작 중',error:'장치 오류'};
const number=(v)=>v==null?'—':Number(v).toFixed(2);
document.querySelector('#wb').addEventListener('change',async e=>{try{let r=await fetch('/camera',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({wbmode:Number(e.target.value)})}); if(!r.ok)throw Error();document.querySelector('#wb-note').textContent='설정을 적용했습니다. 판정 자료를 다시 수집합니다.'}catch(e){document.querySelector('#wb-note').textContent='설정을 적용하지 못했습니다.'}});
async function poll(){try{let r=await fetch('/status.json',{cache:'no-store'});let s=await r.json();
let fresh=s.prediction_age_s!==null&&s.prediction_age_s<1;
document.querySelector('#label').textContent=s.state==='error'?'장치 오류':fresh?(names[s.state]||s.state):'새로운 판정 대기 중';
document.querySelector('#model').textContent='MobileNet · '+s.model;
document.querySelector('#engine').textContent=s.engine;
const usable=fresh&&s.camera_probability!==null&&s.camera_probability!==undefined;
for(let [key,value] of [['camera',usable?s.camera_probability:null],['ordinary',usable?1-s.camera_probability:null]]){
document.querySelector('#'+key+'-p').textContent=value===null?'판정 보류':(100*value).toFixed(1)+'%';
document.querySelector('#'+key+'-bar').style.width=value===null?'0%':(100*value)+'%';
let track=document.querySelector('#'+key+'-track');if(value===null)track.removeAttribute('aria-valuenow');else track.setAttribute('aria-valuenow',(100*value).toFixed(1));}
document.querySelector('#ema').textContent='EMA 점수: '+(fresh&&s.ema_score!=null?(100*s.ema_score).toFixed(1)+'%':'—')+' · 유효한 프레임 '+(s.n_frames||0)+'/10장';
document.querySelector('#stats').textContent=[
'실행 방식: '+s.engine,
'AI가 분석한 속도: 초당 '+number(s.inference_fps)+'장',
'영상 표시 속도: 초당 '+number(s.preview_fps)+'장',
'촬영 후 판정까지: '+number(s.capture_to_decision_ms)+' ms',
'카메라 안경 점수: '+number(s.camera_probability),
'EMA 점수: '+number(s.ema_score)+' · 수집: '+(s.n_frames||0)+'/10장',
s.reason==='geometry_missing'?'정면 얼굴이 보이도록 카메라를 맞춰 주세요.':'',
s.reason==='multiple_faces'?'한 사람씩 검사해 주세요.':'',s.error||''
].filter(Boolean).join('\n');
}catch(e){document.querySelector('#label').textContent='연결 끊김'}setTimeout(poll,500)}poll();
</script></html>'''


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--host', required=True, help='Private Tailscale IP; do not expose publicly')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--log-dir', required=True)
    parser.add_argument('--direct-trt', action='store_true')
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
    camera = CsiCapture().start()

    def inference():
        try:
            runtime = NanoRuntime(args.bundle, providers=('cpu',), direct_trt=args.direct_trt)
            (log_dir / 'environment.json').write_text(json.dumps(runtime.info, indent=2))
            ema = TemporalEMA()
            count = None
            settings_version = 0
            stamps = deque(maxlen=50)
            due = time.monotonic()
            with (log_dir / 'predictions.jsonl').open('a', buffering=1) as log:
                while not stop.is_set():
                    if stop.wait(max(0, due-time.monotonic())):
                        break
                    due = max(due + .2, time.monotonic())
                    try:
                        frame, stamp, count = camera.latest(newer_than=count, timeout=2)
                    except RuntimeError as exc:
                        ema.reset()
                        with lock:
                            state.update(state='error', error=str(exc), camera_probability=None, ema_score=None, n_frames=0)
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
                    if not stamps:
                        profile.disable()
                        import pstats
                        with (log_dir / 'startup-profile.txt').open('w') as report:
                            pstats.Stats(profile, stream=report).sort_stats('cumulative').print_stats(20)
                    decision = ema.update(result.get('camera_probability'), stamp, result.get('estimated_glasses_box'))
                    done = time.monotonic()
                    stamps.append(done)
                    fps = (len(stamps)-1)/(stamps[-1]-stamps[0]) if len(stamps)>1 else 0.
                    record = dict(result, **decision)
                    record.update(capture_to_decision_ms=round((done-stamp)*1000, 2),
                                  inference_fps=round(fps, 2), frame=count, timestamp=time.time())
                    with lock:
                        state.pop('error', None)
                        for key in ('preprocessing_ms', 'inference_ms', 'geometry_confidence', 'estimated_glasses_box'):
                            state.pop(key, None)
                        state.update(record)
                        state['frames'] += 1
                        times['prediction'] = done
                    log.write(json.dumps(record)+'\n')
        except Exception as exc:
            with lock:
                state.update(state='error', error=str(exc))
            print('INFERENCE ERROR: '+str(exc), flush=True)

    def preview():
        count = None
        stamps = deque(maxlen=50)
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
                canvas = frame.copy()
                fresh = prediction_stamp is not None and time.monotonic()-prediction_stamp < 1
                if fresh and prediction.get('camera_probability') is not None and prediction.get('estimated_glasses_box'):
                    x0,y0,x1,y1 = prediction['estimated_glasses_box']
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
            with lock:
                state.update(state='error', error=str(exc))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/camera':
                self.send_error(404)
                return
            if self.headers.get('Origin') not in (None, 'http://{}:{}'.format(args.host, args.port)):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 100:
                    raise ValueError('Invalid request length')
                mode = json.loads(self.rfile.read(size))['wbmode']
                camera.set_white_balance(mode)
                with lock:
                    settings['version'] += 1
                    state.update(state='collecting', camera_probability=None, ema_score=None, n_frames=0)
                self.send_response(204)
                self.end_headers()
            except (ValueError, KeyError, TypeError):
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
            if path == '/status.json':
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
