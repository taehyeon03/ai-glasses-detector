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


PAGE = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")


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
    models = {'mobilenet-crop-s44': dict(bundle=args.bundle, display_name='안경 영역 MobileNet',
                                       direct_trt=args.direct_trt, detector_trt=args.direct_trt)}
    parts = Path(args.bundle).resolve().parent/'nano-parts-gate-s44'
    if (parts/'device-validation.json').is_file():
        models['parts-gate-s44'] = dict(bundle=str(parts), display_name='전체 안경과 부위를 결합한 MobileNet',
                                      direct_trt=False, detector_trt=args.direct_trt)
    daepil = Path(args.bundle).resolve().parent / 'nano-daepil-test'
    pending = []
    if all((daepil / name).is_file() for name in ('mobileclip-trained.onnx', 'yoloe-26n-seg.onnx')):
        models['daepil-best'] = dict(bundle=str(daepil), display_name='대필의 YOLOE + MobileCLIP',
                                     direct_trt=False, detector_trt=False, daepil=True)
    else:
        pending.append(dict(key='daepil-best',display_name='대필의 YOLOE + MobileCLIP',available=False,reason='가중치 필요'))
    for key,folder,title in [('dino-max-s42','nano-dino-max-s42','세 부위 DINOv2 (최댓값)'),
                              ('detr-wide-roi-s42','nano-detr-wide-roi-s42','넓은 안경 영역 DETR')]:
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
    for key,folder,title,kind in [('m4-yolo11n','nano-m4-yolo11n','전체 화면 YOLO11n','single_stage'),
                                  ('m6-clip-b32','nano-m6-clip-b32','YOLOE + CLIP ViT-B/32','clip_crop'),
                                  ('m0r-mobileclip','nano-m0r-mobileclip','재학습한 YOLOE + MobileCLIP','clip_crop')]:
        bundle = Path(args.bundle).resolve().parent/folder
        proof = bundle/'device-validation.json'
        if proof.is_file():
            validated = json.loads(proof.read_text())
            engine_sha256 = (validated.get('tensorrt_engine_sha256')
                             if args.direct_trt and kind == 'single_stage' else None)
            models[key] = dict(bundle=str(bundle),display_name=title,direct_trt=False,detector_trt=False,kind=kind,
                               expected_sha256=validated.get('model_sha256'), engine_sha256=engine_sha256)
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
                                runtime = SingleStageYoloRuntime(model['bundle'], engine_sha256=model['engine_sha256'],
                                                               require_box=True)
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
                            engine = ('TensorRT 8 FP16 (GPU) · YOLO11n 단일 모델'
                                      if 'TensorRT8-direct' in runtime.info['providers_used'] else
                                      'ONNX Runtime CPU · YOLO11n 단일 모델')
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
            elif path == '/sounds/ordinary-glasses-ko.mp3':
                voice = Path(__file__).with_name('sounds') / 'ordinary-glasses-ko.mp3'
                try:
                    payload, kind = voice.read_bytes(), 'audio/mpeg'
                except OSError:
                    self.send_error(404)
                    return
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
