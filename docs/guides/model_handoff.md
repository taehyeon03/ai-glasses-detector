# 모델별 가중치와 실행 안내

대필의 YOLOE·MobileCLIP 실험과 태현의 YuNet·DINOv2/MobileNet 경로는 서로 다른 가중치와 입력 방식을 사용합니다. GitHub에는 실행 코드와 기록이 있습니다. 대필의 학습 가중치와 비교 클립은 아래 Google Drive에서 받습니다. 태현의 모델 묶음은 담당자가 팀 내부에서 전달합니다.

## 대필 · YOLOE와 MobileCLIP

**프레임 → YOLOE-26n-seg 안경 탐지 → 정사각형 크롭 → MobileCLIP-S0 분류 → 2단계 판정**

PC PyTorch 실험입니다. YOLOE는 eyeglasses 프롬프트를 사용합니다. 추론 크기는 640이고 검출 신뢰도 기준은 0.15입니다. 최고 신뢰도 박스의 긴 변을 1.20배 하여 정사각형으로 자릅니다. 검출 박스가 없으면 전체 프레임을 사용합니다. MobileCLIP의 입력은 256×256입니다.

영상 실험은 초당 2프레임을 사용했습니다. 카메라 안경 점수 0.50 이상인 프레임이 최근 최대 4개 중 2개 나오면 의심을 표시합니다. 첫 구간과 겹치지 않는 다음 최대 4개 중 기준을 넘는 프레임이 2개 나오면 경고합니다.

### 필요한 파일

[Google Drive 공유 폴더](https://drive.google.com/drive/folders/1c_cDM195-sRvp_saK3hEcW9QgygUcoVI)에서 [camera-glasses-trained-weights.zip](https://drive.google.com/file/d/1XkIcNKHNpzTVtjQfkEV2dsDVcjrEgtll/view?usp=drivesdk) (42,682,730바이트)을 받아 압축을 풉니다. 링크가 있는 사람은 보기와 다운로드가 가능합니다. ZIP에는 최종 모션 블러 체크포인트, YOLOE 프롬프트 벡터, README, SHA-256 목록, PC 점검 스크립트가 있습니다. 두 공식 체크포인트는 아래에서 받아 같은 models 폴더에 둡니다.

| 파일 | 받는 곳과 역할 |
| --- | --- |
| mobileclip_s0_camera_glasses_motion_blur.pt | 팀 ZIP. 최종 이미지 인코더 체크포인트, 46.13 MB |
| yoloe-26n-eyeglasses-8.4.220.npz | 팀 ZIP. 사용한 안경 프롬프트 벡터 |
| mobileclip_s0.pt | [Apple 공식 가중치](https://huggingface.co/apple/MobileCLIP-S0/resolve/main/mobileclip_s0.pt). 기본 모델과 텍스트 인코더 |
| yoloe-26n-seg.pt | [Ultralytics 공식 가중치](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26n-seg.pt). 안경 위치 검출기 |

최종 체크포인트 SHA-256은 **950a6d5a55987f89bdf66484e12a71dbe7e97e1feced985304be50c35564d0e4**입니다. Apple 기본 모델을 reparameterize=False로 만든 뒤 체크포인트의 image_encoder 항목을 엄격히 로드합니다. ZIP의 점검 스크립트가 네 파일의 해시와 두 모델의 로딩을 검사합니다. 압축을 푼 폴더에서 실행합니다.

    python smoke_test.py --device cuda

실험 환경은 Python 3.12, PyTorch 2.8.0+cu128, Ultralytics 8.4.220, [MobileCLIP 소스 커밋](https://github.com/apple-aiml-research/ml-mobileclip/tree/48faa0fea4b08d74188b3841771aca6ff2c92852)입니다.

| 확인할 내용 | GitHub 경로 |
| --- | --- |
| 실험 흐름과 조건 | [모델 동작](../../models/daepil_yoloe_mobileclip/model-runtime.md), [모션 블러와 2단계 경고](../../models/daepil_yoloe_mobileclip/experiment-log.md) |
| 프레임 점수로 경고 재현 | [판정 코드](../../pipeline/two_stage_warning.py), [재생 스크립트](../../scripts/replay_two_stage_warning.py), [저장 점수](../../models/daepil_yoloe_mobileclip/scores.json) |
| 이전 학습과 크롭 실험 | [파인튜닝](../experiments/mobileclip-finetune-pilot.md), [YOLOE 크롭 비교](../experiments/yoloe-mobileclip-crops.md) |

저장소 루트에서 아래 명령을 실행하면 저장 점수로 의심·경고 결과를 재현할 수 있습니다.

    python -m scripts.replay_two_stage_warning models/daepil_yoloe_mobileclip/scores.json replay.json

새 입력 추론에 필요한 모델 로딩은 ZIP의 예제를 참고합니다. 이 모델의 Nano용 ONNX·TensorRT 엔진과 보드 실측은 준비 중입니다.

### 비교용 테스트 클립

[영상 11개 바로 보기](https://drive.google.com/drive/folders/1zuAj-Idos7CGhfl4NWtQXV_pLGu1vj-G) · [전체 ZIP 다운로드](https://drive.google.com/file/d/1506RSvhnKDueQhDtNWA4BRLq_cSBLMZW/view?usp=drivesdk) (42,231,324바이트)

팀 촬영 원본 11개에서 각각 3초를 추출했습니다. 일반 안경 7개와 카메라 안경 4개이며, 각 클립은 30 fps, 90프레임이고 음성은 없습니다. Drive 폴더의 MP4를 열면 개별 영상을 확인할 수 있습니다. 영상 변환이 끝나지 않았다면 원본 MP4를 다운로드합니다.

ZIP의 `clip_manifest.csv`에는 정답, 원본 식별자, 추출 구간과 원본·클립 SHA-256이 있습니다. `sampling.json`에는 seed 42와 중복 원본 제외 기준이 있습니다. 두 모델을 비교할 때 같은 클립과 구간을 사용합니다.

이 3초 클립 묶음은 별도 비교 입력입니다. 기존 문서의 실촬영 11개 원본 영상 성능을 이 클립의 평가 결과로 해석하지 않습니다. 보류 테스트 1,500장과도 별개입니다.

| 패키지 | SHA-256 |
| --- | --- |
| camera-glasses-trained-weights.zip | `ba716fdfb76460664c891a354884afb70068059ac5c2bbd53f7823cc2990fe0f` |
| eyewear-comparison-11-clips.zip | `fb783ad388a4f9f10288779ef2748a56e0b1aeb28ad4b0d636bf059d5dab80d9` |

## 태현 · YuNet과 DINOv2/MobileNet

**프레임 → YuNet 얼굴 기준점 → 안경 영역 또는 세부 영역 → 분류 → EMA 판정**

DINOv2 부위 모델은 얼굴 기준점에서 좌·중앙·우 영역을 자르고 고정된 특징 추출기에 넣습니다. MobileNetV3-Small은 안경 영역을 쓰는 경량 후보입니다. 공통 영상 평가의 EMA 설정은 초당 5프레임, 2초, alpha 0.3입니다. 얼굴 기하나 필요한 점수가 부족하면 판정을 보류합니다.

| 목적 | 모델 묶음 또는 진입점 |
| --- | --- |
| 노트북 카메라 기본 모델 | mobilenet-crop-s44 · [카메라 시험 안내](camera_testing.md) · [실행 스크립트](../../tools/preview_camera.sh) |
| Nano 실행 후보 | pilot-dinov2_frozen_mil-s42, mobilenet-crop-s44 · [Nano 가이드](../../hw/JETSON.md) · [보드 실행기](../../hw/run_detector.py) |
| 학습과 분석 | [DINOv2 입력 영역](../../experiments/dino_input_regions/README.md), [MobileNet 입력 영역](../../experiments/mobilenet_inputs/README.md), [교사·학생 비교](../../experiments/teacher_student/README.md) |
| 구현 | [ONNX 추론](../../camera_glasses/inference/onnx.py), [공통 시간 판정](../../pipeline/decision.py) |

태현에게 시험 목적에 맞는 ONNX 묶음을 전달받습니다. Nano 가이드에 있는 두 묶음과 별도 연구 체크포인트인 dino-max-s42, dino-mean-s42는 이름과 실행 요건이 다릅니다. hw.run_detector의 --bundle 옵션에는 Nano용 묶음 폴더 경로를 지정합니다. 보드의 속도·메모리 검증은 실측 로그로 확인합니다.

## 같은 입력으로 비교할 때

- 두 모델에 동일한 허가 영상과 구간을 사용합니다. [공유 영상 평가](shared_video_evaluation.md)의 JSONL 형식에 맞춰 점수를 저장하면 공통 EMA 규칙으로 비교할 수 있습니다.
- 모델별 가중치 파일명이나 SHA-256, 전처리, 검출 누락·판정 보류를 기록합니다. 각 모델 고유 경고 방식의 결과에는 초당 프레임과 판정 규칙도 기록합니다.
- 합성 검증, 별도 보류 테스트, 실제 영상의 지표에는 평가셋 이름과 표본 수를 함께 적습니다. 2단계 경고와 EMA를 각자 적용한 수치는 시간 판정의 영향도 포함합니다.
