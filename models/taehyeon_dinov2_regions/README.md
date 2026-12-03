# 태현 DINO 최고 모델 · YuNet 부위 crop + DINOv2-Small 고정 특징 분류기

> 묶음 이름: **`pilot-dinov2_frozen_mil-s42`** (mode `dinov2_frozen_mil`, seed 42)
> Jetson Nano 1순위 모델입니다 ([hw/JETSON.md](../../hw/JETSON.md)).

## 왜 이 버전인가

DINOv2 계열 중 공개 영상에서 가장 높고, 이미 ONNX → Nano 묶음 경로가 있는 버전입니다.

| 평가 | 결과 |
| --- | --- |
| 합성 테스트 1,500장 macro-F1 | 97.07% |
| YouTube 72구간 macro-F1 | **91.11%** (일반 오탐 0/24, 카메라 탐지 42/48) |
| 같은 72구간 · MobileCLIP 파인튜닝 | 51.85% (비교용) |

같은 구조의 다른 분류 헤드도 비교했습니다. 아직 ONNX 묶음은 없습니다.

| 버전 | 특징 | 결과 |
| --- | --- | --- |
| `dino-max-s42` (최대값 prototype) | 정면 성능 최고 | YouTube 정면 37구간 94.17%, 제공 영상 정면 7구간 100% |
| `dino-mean` (평균 특징 선형) | seed 편차 최소 | 5 seed 72구간 89.43% ± 0.62 |

다음 후보로는 `dino-max-s42`를 ONNX로 내보내 같은 Nano 절차로 시험하는 것을 권합니다.

## 구성

1. YuNet 얼굴 기준점으로 안경 영역과 좌·중앙·우 세 부위를 자릅니다 (가로 영상은 letterbox).
2. DINOv2-Small(ViT-S/14) 특징은 고정하고 부위 분류 헤드만 학습합니다.
3. 영상에서는 초당 5장, 2초 구간, EMA alpha 0.3, 임계값 0.5로 판정합니다.

## 코드와 설정

| 역할 | 위치 |
| --- | --- |
| 학습 | `python -m camera_glasses.training.teacher_student --config configs/experiments/teacher_student_comparison.json` |
| 설정 | [teacher_student_comparison.json](../../configs/experiments/teacher_student_comparison.json) |
| PC 추론 (ONNX) | `camera_glasses/inference/` |
| Nano 묶음 변환 | `scripts/make_nano_bundle.py` |
| Nano 실행 | [hw/](../../hw/README.md) (`hw.run_detector`) |

## 근거 실험

| 실험 | 내용 |
| --- | --- |
| [teacher_student](../../experiments/teacher_student/README.md) | 이 묶음을 학습하고 72구간을 평가한 원래 실험 |
| [dino_input_regions](../../experiments/dino_input_regions/README.md) | 전체 사진 · 안경 영역 · 세 부위 입력 비교 |
| [region_proof_controls](../../experiments/region_proof_controls/README.md) | 위치 대조와 최대값/평균 선형 헤드 비교 |
| [ema_decisions](../../experiments/ema_decisions/README.md) | EMA 시간 판정 규칙 |
| [youtube_frontal_evaluation](../../experiments/youtube_frontal_evaluation/README.md) | 정면 구간 평가 |
| [worn_video_evaluation](../../experiments/worn_video_evaluation/README.md) | 직접 촬영한 착용 영상 평가 |

## 가중치 위치

가중치는 Git에 없습니다.
학습 PC의 `~/.local/share/ai-glasses-models/pilot-dinov2_frozen_mil-s42` 묶음을 사용합니다.
Nano용 묶음은 `scripts/make_nano_bundle.py`로 만든 `nano-dinov2-s42`입니다.
받는 방법은 [모델별 가중치와 실행 안내](../../docs/guides/model_handoff.md#태현--yunet과-dinov2mobilenet)에 있습니다.
