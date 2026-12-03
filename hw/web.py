"""Development web view for the Nano (FR-06): live image, score, decision and alert sound.

Open http://<nano-tailscale-ip>:8765/ in a browser.
- The page shows the newest frame with the estimated glasses box, the score and the state.
- When the decision raises an alert, the browser plays the alert sound once
  (press the sound button once first; browsers block sound until the page is clicked).
- The Nano speaker plays the same alert through hw.alert.AlertController.

Frames are kept only in memory and are never written to disk.
Bind address 0.0.0.0 makes the page reachable over Tailscale; use it only on a private network.
Python 3.6 has no http.server.ThreadingHTTPServer, so a ThreadingMixIn server is used.
"""
import json
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>카메라 안경 검사</title>
<style>
:root{--bg:#111;--fg:#eee;--muted:#999;--ok:#2e7d32;--warn:#c62828;--wait:#555}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:12px 16px}
img{width:100%;border-radius:8px;background:#000}
#state{font-size:28px;font-weight:700;padding:12px 16px;border-radius:8px;margin:12px 0;background:var(--wait)}
#state.alert{background:var(--warn)} #state.ok{background:var(--ok)}
.row{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted)} .row b{color:var(--fg)}
button{font-size:16px;padding:8px 14px;border-radius:6px;border:0;cursor:pointer}
</style></head><body><main>
<img src="/stream.mjpg" alt="camera">
<div id="state">대기</div>
<div class="row"><span>점수 <b id="score">-</b></span><span>EMA <b id="ema">-</b></span>
<span>FPS <b id="fps">-</b></span><span>지연 p95 <b id="lat">-</b> ms</span><span>경고 <b id="alerts">0</b>회</span>
<span>스피커 <b id="spk">-</b></span></div>
<p><button id="sound">브라우저 소리 켜기</button> <span id="soundState" class="row"></span></p>
<audio id="beep" src="/sound/camera_suspected.wav" preload="auto"></audio>
</main><script>
const LABEL={alert:"카메라 안경 의심",alerted:"카메라 안경 의심 (경고 완료)",cooldown:"카메라 안경 의심",
 camera_glasses:"카메라 안경 의심",ordinary_glasses:"일반 안경",collecting:"판정 중",watching:"판정 중",
 reset:"얼굴 없음",no_score:"얼굴 없음",low_confidence:"판정 중",waiting:"대기"};
let soundOn=false,lastAlert=null;
document.getElementById("sound").onclick=()=>{const a=document.getElementById("beep");
 a.play().then(()=>{a.pause();a.currentTime=0;soundOn=true;document.getElementById("soundState").textContent="소리 켜짐";})
 .catch(e=>{document.getElementById("soundState").textContent="소리 오류: "+e;});};
async function poll(){try{const s=await (await fetch("/status",{cache:"no-store"})).json();
 const el=document.getElementById("state");el.textContent=LABEL[s.state]||s.state;
 el.className=["alert","alerted","cooldown","camera_glasses"].includes(s.state)?"alert":(s.state==="ordinary_glasses"?"ok":"");
 document.getElementById("score").textContent=s.score==null?"-":s.score.toFixed(3);
 document.getElementById("ema").textContent=s.ema==null?"-":s.ema.toFixed(3);
 document.getElementById("fps").textContent=s.fps==null?"-":s.fps.toFixed(1);
 document.getElementById("lat").textContent=s.latency_p95==null?"-":Math.round(s.latency_p95);
 document.getElementById("alerts").textContent=s.alerts;
 document.getElementById("spk").textContent=s.speaker||"-";
 if(lastAlert!==null&&s.alert_id>lastAlert&&soundOn){const a=document.getElementById("beep");a.currentTime=0;a.play();}
 lastAlert=s.alert_id;}catch(e){}setTimeout(poll,300);}
poll();
</script></body></html>
"""


class _Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebView:
    def __init__(self, port=8765, host="0.0.0.0", sounds_dir=None, width=640, quality=70):
        self.width = width
        self.quality = quality
        self.sounds_dir = Path(sounds_dir) if sounds_dir else None
        self._lock = threading.Condition()
        self._jpeg = None
        self._frame_id = 0
        self._status = dict(state="waiting", score=None, ema=None, fps=None, latency_p95=None,
                            alerts=0, alert_id=0, speaker=None, time=time.time())
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body, kind):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/":
                    self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/status":
                    with view._lock:
                        body = json.dumps(view._status).encode("utf-8")
                    self._send(200, body, "application/json")
                elif path.startswith("/sound/") and view.sounds_dir is not None:
                    name = Path(path).name
                    file = view.sounds_dir / name
                    if name.endswith(".wav") and file.is_file():
                        self._send(200, file.read_bytes(), "audio/wav")
                    else:
                        self._send(404, b"not found", "text/plain")
                elif path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    last = -1
                    try:
                        while True:
                            with view._lock:
                                view._lock.wait_for(lambda: view._frame_id != last, timeout=5)
                                jpeg, last = view._jpeg, view._frame_id
                            if jpeg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self._send(404, b"not found", "text/plain")

        self.server = _Server((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, name="web", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def publish(self, bgr, prediction, decision, alerts, speaker_status=None, fps=None, latency_p95=None):
        """Draw the box and state on a small copy of the frame and update the status."""
        scale = self.width / float(bgr.shape[1])
        small = cv2.resize(bgr, (self.width, int(round(bgr.shape[0] * scale))))
        state = decision.get("state", "waiting")
        warn = state in ("alert", "alerted", "cooldown", "camera_glasses")
        color = (40, 40, 220) if warn else (60, 180, 60)
        box = prediction.get("estimated_glasses_box")
        if box:
            x0, y0, x1, y1 = [int(round(v * scale)) for v in box]
            cv2.rectangle(small, (x0, y0), (x1, y1), color, 2)
        score = prediction.get("camera_probability")
        text = "{} {}".format(state, "-" if score is None else "{:.2f}".format(score))
        cv2.putText(small, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        ok, encoded = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        with self._lock:
            if ok:
                self._jpeg = encoded.tobytes()
                self._frame_id += 1
            status = self._status
            status.update(state=state, score=score, ema=decision.get("ema_score"), fps=fps,
                          latency_p95=latency_p95, alerts=alerts, time=time.time())
            if decision.get("alert"):
                status["alert_id"] += 1
                status["speaker"] = speaker_status
            self._lock.notify_all()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
