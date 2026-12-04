# YuNet 얼굴 랜드마크 대신 YOLOE 안경 박스로 입력을 자른 비교

## 원래 발표에서 이번 실험까지

- 출발점이 된 슬라이드와 원래 방법: 슬라이드 33과 38은 YOLOE로 안경을 찾고 잘라 분류하는 흐름을 제시했다.
- 원래 방법으로 해결하려던 문제: 슬라이드 12는 안경만 잘라 분류해야 작은 차이를 볼 수 있다고 했다.
- 이후 실험에서 실제로 확인한 한계와 근거: 우리 세 모델은 YuNet 얼굴 랜드마크로 안경 영역을 계산한다. 11개 클립에서 YuNet은 165프레임 중 29프레임을 놓쳤다.
- 이번에 바꾼 이유: 대필 모델은 YOLOE로 안경을 직접 찾는다. 같은 검출기를 쓰면 점수가 빠지는 프레임이 줄어드는지 확인하려고 했다.
- 원래 발표 이후에 새로 추가한 내용: YOLOE 박스를 YuNet 눈 위치로 바꾸는 변환을 새로 만들었다(`hw/yoloe_glasses_crop.py`).

## 확인하려는 문제

얼굴 검출 실패로 생기는 판정 보류를 줄이려고 한다.

## 가설

실행 전 가설은 다음과 같았다.
YOLOE 박스를 쓰면 보류가 줄어들 것이다.
그러면 카메라 안경 클립의 재현율이 유지되거나 오를 것이다.

## 비교 조건

- 기준 모델: 배포 번들 `nano-dino-max-s42`와 `nano-detr-wide-roi-s42`와 `nano-mobilenet-crop-s44`
- 바꾼 방법: 검출기만 YuNet에서 YOLOE-26n-seg(대필 번들과 같은 ONNX)로 바꿨다.
- 변환: YOLOE 박스에서 두 눈의 위치를 추정했다. 비율은 train 분할 800장에서만 정했다. 눈 간격은 박스 폭의 0.384배였다. 눈 중심의 세로 위치는 박스 중심보다 박스 높이의 0.095배만큼 위였다.
- 동일하게 유지한 조건: 분류 모델과 ROI 규칙과 부위 규칙과 임계값 0.5와 다수결 규칙
- 데이터의 위치와 revision: 11개 검증 클립(Drive 폴더 1VJe4bFg4_nxC5pUcvURBAdKdGtWnjArL)과 Nano 실시간 일반 안경 998프레임
- seed와 임계값: 보정 표본 seed 20261203, 임계값 0.5
- 설정 파일: `yoloe-eye-calibration-train.json`(5070ti `clips11-eval-20261203/`)

## 실행과 기록

- 실행 명령: `python tools/evaluation/eval_validation_clips.py ... --yoloe ... --calibration ...` 그리고 `score_frames.py ... --yoloe=... --calibration=...`
- Git commit과 변경 여부: 45d9971, 변경 있음
- 실행 환경: 5070ti CPU, onnxruntime
- 비공개 산출물의 위치: `clips11-eval-20261203/results-yoloe-crop`, `live-ordinary-raw-20261203/scores-yoloe-crop`
- 필수 로그를 검사한 결과: 학습이 없는 추론 비교라 `validate_run` 대상이 아니다.

## 결과와 해석

| 모델 | 검출기 | 클립 점수 없음 | 클립 카메라 프레임 0.5 이상 | 클립 일반 프레임 0.5 이상 | 11클립 다수결 | 실시간 일반 안경 경보 상태 비율 |
|---|---|---:|---:|---:|---|---:|
| DINO max | YuNet | 29/165 | 86% | 2% | 4/4, 0/7 | 50% |
| DINO max | YOLOE | 23/165 | 92% | 0% | 2/4, 0/7 | 59% |
| DETR | YuNet | 29/165 | 96% | 17% | 4/4, 0/7 | 3% |
| DETR | YOLOE | 23/165 | 100% | 29% | 2/4, 0/7 | 30% |
| MobileNet | YuNet | 29/165 | 54% | 0% | 2/4, 0/7 | 0% |
| MobileNet | YOLOE | 23/165 | 61% | 0% | 1/4, 0/7 | 0% |

관측: YOLOE는 점수 없는 프레임을 29개에서 23개로 줄였다.
관측: 다수결 클립 탐지는 세 모델 모두 줄었다. DINO와 DETR은 07과 11을 놓쳤다. MobileNet은 04도 놓쳤다.
관측: 실시간 일반 안경에서 DINO와 DETR의 경보 시간이 늘었다.
해석: 추정한 눈 위치는 학습 때의 YuNet 영역과 어긋난다. 그래서 모델 입력의 분포가 달라졌다.
해석: 검출 범위가 조금 넓어진 이득보다 입력 분포가 어긋난 손해가 컸다.
관측: MobileNet은 YOLOE 박스로 바꿔도 실시간 경보가 0%였다. 프레임 단위로는 997장 중 0.5%가 0.5 이상이었다.

## 다음 실험으로 이어지는 질문

YOLOE 박스를 쓰려면 모델도 YOLOE crop으로 학습해야 한다.

## 후속 실험: YOLOE 영역으로 다시 학습

- 바꾼 조건: 학습과 검증과 테스트와 배포의 crop을 모두 YOLOE에서 계산한 영역으로 바꿨다.
- 새 증강은 넣지 않았다. 다른 학습 설정은 기존 실행과 같다.
- YOLOE 박스는 원본 10,000장에서 한 번 계산했다(`clip-view-sources-v1/boxes.json`).
- 캐시 생성: `python -m camera_glasses.data.yoloe_geometry_views --config configs/experiments/yoloe_geometry_views.json`
- 학습: `python -m camera_glasses.training.detector_motion_augmentation --config configs/experiments/yoloe_geometry_training_<model>.json`
- 실행 폴더: 5070ti `runs/yoloe-geometry-training-{dino,mobilenet,detr}-20261203`
- 필수 로그를 검사한 결과: 세 실행과 추가 seed 실행(DINO 43, 44, MobileNet 45, 46)은 모두 valid였다.
- 결과: 5070ti `model-comparison-20261203/report-20261204/model-comparison.md`의 Y1, Y2, Y3 행

| 모델 | 학습 crop | 배포 crop | val macro-F1 (seed 평균) | 실제 FPR@0.5 | N1 FPR@0.5 | 실제 Recall@0.5 | 클립 다수결 | 오경보/분 |
|---|---|---|---|---:|---:|---:|---|---:|
| MobileNet | YuNet | YuNet | — | 0.1% | 0.1% | 45.0% | 2/4 | 0 |
| MobileNet | YOLOE | YOLOE | 0.9929 ± 0.0019 | 0.0% | 0.0% | 16.7% | 1/4 | 0 |
| DINO max | YuNet | YuNet | — | 56.5% | 62.2% | 71.7% | 4/4 | 10.9 |
| DINO max | YOLOE | YOLOE | 0.9584 ± 0.0045 | 12.5% | 13.8% | 48.3% | 2/4 | 0.82 |
| DETR | YuNet | YuNet | — | 15.9% | 16.0% | 80.0% | 4/4 | 1.9 |
| DETR | YOLOE | YOLOE | 0.9780 (seed 1개) | 0.0% | 0.0% | 48.3% | 2/4 | 0 |

관측: 학습과 배포의 crop을 모두 YOLOE로 맞추자 DINO와 DETR의 실시간 오탐이 크게 줄었다.
관측: 대신 세 모델 모두 실제 Recall과 클립 탐지가 줄었다.
관측: MobileNet은 Recall이 45.0%에서 16.7%로 가장 크게 줄었다.
해석: 입력 분포를 맞추는 것은 오탐에 효과가 있었다. 그러나 카메라 안경을 놓치는 비율도 늘었다.
해석: 모델은 seed 하나의 번들로 채점했다. 카메라 안경은 4개 클립의 60프레임뿐이다.
이 질문은 모델 비교 계획의 M0과 M5에서 다룬다(`experiments/model_comparison_plan`).
crop 흔들기에 강한 학습은 `experiments/detector_motion_augmentation`에서 다룬다.

## 실제 환경에서의 평가

- 실제 착용한 카메라 안경: pending
- Jetson Nano 4GB: pending
- Nano에서 측정한 p50/p95 지연: pending
- 전체 RAM의 최대값: pending
- 30분 동안 동작한 결과: pending
