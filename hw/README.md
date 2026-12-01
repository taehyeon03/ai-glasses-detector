# hw — 하드웨어 코드

이 폴더에는 Jetson Nano에서 실행할 하드웨어 코드를 둔다.
현재는 경고 스피커만 구현되어 있다.
카메라 입력과 GPIO LED·버튼은 이후에 같은 폴더에 추가한다.
이 폴더의 코드는 JetPack 4.6의 Python 3.6에서 동작해야 한다.
PyTorch와 Ultralytics는 이 폴더에서 import하지 않는다.

| 파일 | 역할 |
| --- | --- |
| `speaker.py` | WAV 파일을 막힘 없이 재생한다. Nano에서는 ALSA `aplay`를 사용한다. |
| `alert.py` | 프레임 판정 결과를 받아 경고음을 재생하고 이벤트 로그를 남긴다. |
| `tones.py` | 표준 라이브러리만으로 알림음 WAV를 만든다. |
| `check_speaker.py` | Nano에서 스피커 연결과 경고 흐름을 점검한다. |
| `speaker.example.json` | 스피커 장치와 판정 창 설정의 예시다. |
| `nano_runtime.py` | Nano용 모델 실행기다. 브랜치의 `Runtime`과 같은 전처리를 사용한다. |
| `yunet.py` | OpenCV가 오래된 보드에서 YuNet을 onnxruntime으로 실행한다. |
| `camera.py` | CSI·USB 카메라에서 가장 최근 프레임만 가져온다. |
| `run_detector.py` | 카메라→모델→판정→스피커를 실행하고 지연·메모리·온도를 기록한다. |
| `jetson_check.sh` | 보드 환경을 점검하고 `trtexec`로 FP16 엔진을 만든다. |
| `JETSON.md` | Nano 첫 실측 순서다. |
| `sounds/` | 재생할 WAV 파일을 둔다. 생성 파일이므로 Git에 올리지 않는다. |

프레임 판정 로직은 하드웨어와 무관하므로 `pipeline/decision.py`에 있다.
기본 판정은 영상 평가와 같은 EMA(alpha 0.3, 2초, 10장)다. `"mode": "vote"`로 10프레임 중 7프레임 규칙을 쓸 수 있다.

## 동작 방식

```mermaid
flowchart LR
    R["Runtime.predict()<br/>camera_probability"] --> V["FrameVote<br/>최근 10프레임 중 7프레임"]
    V -->|alert| S["Speaker.play()<br/>aplay 자식 프로세스"]
    V --> L["이벤트 로그 JSONL<br/>시각·점수·모델 버전"]
```

- 점수가 기준 이상이면 그 프레임은 카메라 안경 표를 얻는다.
- 신뢰도 max(p, 1-p)가 `min_confidence`보다 낮은 프레임은 표를 얻지 못한다.
- 얼굴이 연속 3프레임 사라지면 판정 창을 비운다. 다른 사람의 프레임을 합치지 않기 위해서다.
- 경고 후 5초 동안은 다시 경고하지 않는다.
- 재생은 자식 프로세스로 시작한다. 카메라 루프는 기다리지 않는다.
- 스피커가 재생 중이거나 고장 났으면 요청을 버리고 로그에 남긴다. 요청을 쌓지 않는다.
- 이벤트 로그에는 영상과 얼굴 이미지를 저장하지 않는다.

## 1. PC에서 음성 파일 만들기

Nano에서는 음성을 합성하지 않는다.
PC에서 만든 WAV를 Nano로 복사한다.

```bash
# 알림음만 만든다 (네트워크와 추가 패키지가 필요 없다)
python scripts/make_alert_sounds.py --engine tone

# 알림음 뒤에 한국어 음성을 붙인다 (pip install edge-tts, ffmpeg 필요)
python scripts/make_alert_sounds.py --engine edge --voice ko-KR-SunHiNeural

scp hw/sounds/*.wav hw/sounds/manifest.json nano@<NANO_IP>:~/ai-glasses-detector/hw/sounds/
```

경고 문구는 "카메라 안경이 의심됩니다. 잠시 멈추고 감독관의 확인을 받아 주세요."다.
AGENTS.md에 따라 촬영 중이라고 말하지 않는다.
문구는 `scripts/make_alert_sounds.py`의 `MESSAGES`에서 바꾼다.
`manifest.json`에는 문구와 엔진과 파일 해시가 기록된다.

## 2. Nano에서 스피커 점검

구형 Jetson Nano에는 3.5 mm 출력이 없다.
USB 스피커 또는 USB 사운드카드를 연결한다.

```bash
sudo apt-get install -y alsa-utils     # aplay, amixer
sudo usermod -aG audio $USER           # 다시 로그인해야 적용된다
aplay -l                               # USB 카드가 보이는지 확인한다

cd ~/ai-glasses-detector
python3 -m hw.check_speaker --record runs/speaker-check.json
python3 -m hw.check_speaker --sound camera_suspected --volume 80
python3 -m hw.check_speaker --simulate
```

`sounds/`에 파일이 없으면 점검 도구가 알림음을 먼저 만든다.
`--simulate`는 일반 안경, 얼굴 없음, 카메라 안경 순서의 가짜 점수로 경고 흐름을 확인한다.
USB 카드를 자동으로 찾지 못하면 `--device plughw:CARD=<이름>,DEV=0`을 지정한다.
`plughw`는 샘플링 주파수와 채널 수를 자동으로 변환한다.
음량 조절 이름은 `amixer -c <카드> scontrols`로 확인한다.
PC에서는 같은 명령이 `winsound` 또는 `null` 백엔드로 동작한다.

## 3. 카메라 루프에 연결하기

```python
from hw.alert import AlertController

controller = AlertController.from_config_file("hw/speaker.example.json", model_version=bundle_sha)
controller.start()                      # 준비 알림음
try:
    for rgb in camera_frames():         # 카메라 코드는 아직 없다
        controller.update(runtime.predict(rgb))
except CameraError as error:
    controller.device_error("camera", error)
finally:
    controller.close()
```

판정 기준 `threshold`는 검증 세트에서 정한 값으로 바꾼다.
테스트 세트로 이 값을 조정하지 않는다.

## 가정과 미확인 사항

- 스피커는 USB 오디오 클래스 장치로 가정했다. I2S 앰프를 쓰면 ALSA 장치 이름만 바꾼다.
- `min_confidence` 기본값 0.6은 이진 분류에 맞춘 가정이다. 요구계획서의 0.5는 3클래스 기준이었다.
- 연속 3프레임 누락 후 초기화하는 값은 가정이다. 실제 FPS에 맞춰 조정한다.
- 실제 Nano에서의 재생 확인, 재생 시작 지연, 30분 연속 동작은 pending이다.
- 이 코드는 PC에서 `null` 백엔드와 가짜 `aplay`로만 시험했다.
