# Jetson Nano 첫 실측 순서

이 문서는 김태현의 영역 분류 모델을 Jetson Nano 4GB에서 처음 실행하는 순서다.
목표는 세 가지를 확인하는 것이다.

1. 모델이 Nano에서 실행되는가?
2. 카메라부터 판정까지 p95 지연과 FPS가 얼마인가?
3. 30분 동안 메모리와 온도가 어떻게 변하는가?

정확도는 이 시험으로 판단하지 않는다.
실제 착용 성능은 별도 평가로 측정한다.

## 0. 어떤 모델을 가져가는가

| 순서 | 묶음 | 이유 |
| --- | --- | --- |
| 1 | `pilot-dinov2_frozen_mil-s42` | 공개 영상 72구간 macro-F1 91.11%다. ONNX 내보내기 경로가 이미 있다. |
| 2 | `mobilenet-crop-s44` | 가장 가볍다. Nano의 기준 속도를 잰다. |

폴더 이름과 위치는 PC에서 실제 경로를 확인한다.
`dino-max-s42`와 `dino-mean-s42`는 아직 PyTorch로만 실행했다.
이 두 모델은 ONNX 묶음을 만든 뒤에 같은 순서로 시험한다.

## 1. PC에서 (전날 밤)

```bash
git pull origin main
pip install onnx onnxruntime        # PC에만 필요하다
python scripts/make_nano_bundle.py ~/.local/share/ai-glasses-models/pilot-dinov2_frozen_mil-s42 --out nano-dinov2-s42
python scripts/make_nano_bundle.py ~/.local/share/ai-glasses-models/mobilenet-crop-s44 --out nano-mobilenet-s44
python scripts/make_alert_sounds.py --engine tone
```

`make_nano_bundle.py`는 원래 묶음을 바꾸지 않는다.
YuNet을 224×224 입력으로 고정한 파일을 추가한다.
TensorRT 8.2는 uint8 입력을 받지 못하므로 입력을 float32로 바꾼다.
바꾼 모델의 출력이 원래 모델과 같은지 검사한다.
최대 차이가 0.0001보다 크면 중단한다.

Nano로 복사한다.

```bash
scp -r nano-dinov2-s42 nano-mobilenet-s44 nano@<NANO_IP>:~/models/
scp hw/sounds/*.wav nano@<NANO_IP>:~/ai-glasses-detector/hw/sounds/
```

## 2. Nano 준비 (처음 한 번)

```bash
git clone https://github.com/taehyeon03/ai-glasses-detector && cd ai-glasses-detector
sudo apt-get install -y python3-pip alsa-utils
pip3 install "numpy<1.20" "Pillow<9"
```

OpenCV는 JetPack에 들어 있는 것을 사용한다.
`pip3 install opencv-python`을 하지 않는다.
pip의 OpenCV에는 GStreamer가 없어서 CSI 카메라를 열지 못한다.

onnxruntime은 [Jetson Zoo](https://elinux.org/Jetson_Zoo#ONNX_Runtime)에서 JetPack 4.6과 Python 3.6에 맞는 GPU wheel을 받는다.

```bash
pip3 install onnxruntime_gpu-<버전>-cp36-cp36m-linux_aarch64.whl
python3 -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
```

`TensorrtExecutionProvider`와 `CUDAExecutionProvider`가 보이면 된다.
GPU wheel을 구하지 못하면 `pip3 install onnxruntime`의 CPU 판으로 먼저 실행한다.

## 3. 환경 점검과 TensorRT 변환

```bash
bash hw/jetson_check.sh ~/models/nano-dinov2-s42 --maxn
bash hw/jetson_check.sh ~/models/nano-mobilenet-s44
python3 -m hw.check_speaker --record runs/speaker-check.json
```

`--maxn`은 10 W 모드와 고정 클럭을 적용한다.
전원은 5V 4A 배럴잭을 사용한다.
결과는 `runs/jetson-check-<시각>/`에 남는다.
`trtexec` 로그의 `PASSED`와 `GPU Compute Time`을 확인한다.

DINOv2 변환이 실패할 수 있다.
위치 임베딩 보간이나 LayerNorm이 TensorRT 8.2에서 막힐 수 있기 때문이다.
그래도 onnxruntime의 TensorRT 실행기는 지원하지 않는 연산만 CUDA로 넘긴다.
따라서 다음 단계는 계속 진행한다.
실패한 로그도 지우지 않는다.

## 4. 모델 속도만 재기

```bash
python3 -m hw.run_detector --bundle ~/models/nano-dinov2-s42 --benchmark-only
python3 -m hw.run_detector --bundle ~/models/nano-dinov2-s42 --benchmark-only --providers cuda,cpu
python3 -m hw.run_detector --bundle ~/models/nano-dinov2-s42 --benchmark-only --providers cpu
```

첫 실행은 TensorRT 엔진을 만드느라 몇 분 걸릴 수 있다.
엔진은 묶음 안의 `trt-cache/`에 저장되어 다음 실행부터 빨라진다.

## 5. 카메라부터 스피커까지

```bash
# 1분 동작 확인
python3 -m hw.run_detector --bundle ~/models/nano-dinov2-s42 --camera csi --seconds 60
# 30분 연속 동작
python3 -m hw.run_detector --bundle ~/models/nano-dinov2-s42 --camera csi --minutes 30
```

초당 5장을 모델에 보낸다.
판정은 영상 평가와 같은 EMA 규칙이다 (alpha 0.3, 2초, 10장, 임계값 0.5).
카메라 안경으로 판정되면 스피커가 울린다.
화면이 거꾸로 나오면 `--flip 2`를 붙인다.
USB 카메라는 `--camera usb:0`을 사용한다.

결과는 `runs/nano-<시각>/`에 저장된다.
사진과 영상은 저장하지 않는다.

| 파일 | 내용 |
| --- | --- |
| `environment.json` | JetPack, 전원 모드, 실행기, 모델 해시 |
| `frames.jsonl` | 프레임별 점수, 판정, 처리 시간 |
| `tegrastats.log` | 1초마다 RAM, CPU·GPU 사용률, 온도 |
| `summary.json` | p50/p95 지연, 실제 FPS, 최대 RAM, 최대 온도 |
| `alerts.jsonl` | 경고 시각, 점수, 스피커 상태 |

`summary.json`의 `capture_to_decision_ms` p95를 목표 200 ms와 비교한다.
`achieved_fps`가 5보다 낮으면 EMA가 10장을 모으지 못해 판정이 계속 보류된다.
이 경우에도 결과를 그대로 기록한다.

## 5-1. 웹 화면으로 보면서 소리 확인

```bash
python3 -m hw.run_detector --bundle ~/models/nano-dinov2-s42 --camera csi --minutes 30 \
  --web-port 8765 --speaker-device plughw:CARD=Device,DEV=0
```

같은 Tailscale 네트워크의 PC에서 `http://<Nano의 Tailscale IP>:8765/`를 연다.
화면에는 카메라 영상과 안경 영역 상자, 점수, EMA, FPS, 지연이 보인다.
`브라우저 소리 켜기`를 한 번 누르면 판정 때 브라우저에서도 소리가 난다.
브라우저는 사용자가 누르기 전에는 소리를 막는다.
카메라 안경으로 판정되면 Nano 스피커와 브라우저에서 한 번만 소리가 난다.
같은 사람이 계속 화면에 있으면 다시 울리지 않는다.
얼굴이 사라지거나 안경 상자가 크게 바뀌면 다음 사람으로 보고 다시 울릴 수 있다.
매번 울리게 하려면 설정의 `once_per_target`을 `false`로 바꾼다.
이미 8765 포트를 쓰는 다른 프로그램이 있으면 먼저 끈다.
영상은 메모리에서만 보여 주고 저장하지 않는다.

## 6. 결과 정리

`runs/jetson-check-*`와 `runs/nano-*` 폴더를 PC로 가져온다.
수치는 `docs/experiments/`에 새 문서로 정리한다.
측정하지 못한 항목은 pending으로 적는다.

## 미리 알고 있는 위험

- DINOv2-Small은 부위 세 개와 전체 영역 하나를 처리한다. MobileNet보다 훨씬 느릴 수 있다.
- 4GB 메모리를 CPU와 GPU가 나눠 쓴다. TensorRT 엔진 빌드 중에 메모리가 부족할 수 있다.
- 이 코드는 PC에서 가짜 모델과 Python 3.13으로만 끝까지 실행했다. Python 3.6 문법 검사는 통과했다.
- Nano 자체에서는 아직 한 번도 실행하지 않았다.
