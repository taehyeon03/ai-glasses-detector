# 태현 · MobileNetV3-Small 안경 영역 분류기 (M1, A1, Y1, C1)

> **이 문서를 읽는 규칙**
> - 문서는 `<!-- SECTION:COMMON -->` 표시가 있는 "공통 기준" 부분과 `<!-- SECTION:LEGACY -->` 표시가 있는 "과거 기록" 부분으로 나뉜다.
> - 다른 모델과 비교할 때는 "공통 기준" 부분의 숫자만 쓴다.
> - "과거 기록" 부분의 숫자는 다른 평가 자료나 다른 판정 규칙으로 낸 값이다. 이 숫자를 다른 모델의 숫자와 비교하지 않는다.
> - "과거 기록" 부분의 숫자를 지금의 성능으로 인용하지 않는다.
> - 공통 기준은 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)에 있다.
> - 이 문서에는 "과거 기록" 부분이 없다. 모든 숫자는 공통 기준으로 냈다.

<!-- SECTION:COMMON -->
이 문서는 MobileNet 계열 네 모델을 설명한다.
네 모델은 구조와 학습 설정이 같다.
입력을 자르는 방법과 학습 증강만 다르다.
결과는 [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)으로 채점했다.

## 한눈에 보기

| ID | 입력 crop | 학습 증강 | 한 줄 결과 |
|---|---|---|---|
| M1 | YuNet 얼굴 기준점 | 없음 | 지금 카메라 서비스의 기본 모델이다. 실제 재현율은 45%다. |
| A1 | YuNet 얼굴 기준점 | crop 흔들기 + motion blur | 실제 재현율 58%로 계열 중 가장 높다. |
| Y1 | YOLOE 상자 + 추정 눈 위치 | 없음 | 실제 재현율 17%로 가장 낮다. |
| C1 | YOLOE 상자 + 추정 눈 위치 | crop 흔들기 + motion blur | 실제 재현율 35%다. |

네 모델 모두 오탐은 거의 0%다.
대신 카메라 안경을 절반 이상 놓친다.
가장 가볍고 빠른 계열이다. 파라미터는 YuNet을 포함해 1.6M이다.

## 공통 구조

1. 안경 영역을 찾는다.
   - M1, A1: YuNet 얼굴 검출기의 두 눈 위치로 안경 영역(ROI)을 만든다.
   - Y1, C1: YOLOE-26n-seg의 안경 상자에서 두 눈 위치를 추정한다. 추정 비율은 train 분할에서 맞췄다(`yoloe-eye-calibration-train.json`). 추정한 눈 위치는 검출한 기준점이 아니다.
2. ROI를 224×224로 자른다. 가로가 긴 화면은 letterbox로 바꾼 뒤 검출한다.
3. MobileNetV3-Small이 두 클래스의 logit을 낸다.
4. softmax의 카메라 안경 확률이 점수다.
5. 얼굴이나 안경 상자를 찾지 못하면 점수가 없다.

## 공통 학습 설정

| 항목 | 값 |
|---|---|
| 구조 | torchvision `mobilenet_v3_small`, 출력층만 2클래스로 바꿈 |
| 시작 가중치 | ImageNet (`mobilenet_v3_small-047dcff4.pth`) |
| 학습하는 파라미터 | 전부 (1,519,906개) |
| 입력 | ROI crop 224×224 |
| optimizer | AdamW, lr 1e-4, weight decay 0.01 |
| scheduler | CosineAnnealingLR (T_max = epoch 수) |
| epoch | 20 |
| batch | 128, AMP |
| 체크포인트 선택 | validation macro-F1이 가장 높은 epoch. 동률이면 FPR이 낮은 epoch, 그다음 loss가 낮은 epoch |
| test | 체크포인트를 고른 뒤 한 번만 평가 |
| 학습 데이터 | `KTH03/camera-glasses-research-20261127` revision `0d8cef1d`, 인물 그룹 7 : 1.5 : 1.5 |
| 증강 (A1, C1) | 대필의 M0과 같은 crop 흔들기(중심 ±5%, 크기 92–120%)와 가로 motion blur(확률 0.5, 길이는 crop 폭의 0.8–2.5%) |

A1과 C1은 매 epoch 원본 사진에서 학습 입력을 다시 만든다.
그래서 흔들린 crop이 원래 ROI 밖의 화소를 볼 수 있다.
validation과 test는 증강하지 않은 고정 입력을 쓴다.

## M1 · 기준 MobileNet

- 실행: 5070ti `runs/mobile-evidence-20261127/mobilenet-roi_crop-s44` (seed 44, 7번째 epoch)
- 설정: 당시 `configs/mobile_evidence.json`, 학습 모듈은 지금의 `camera_glasses.training.mobilenet`
- 같은 설정으로 seed 42, 43, 44를 학습했다. 배포 번들은 seed 44다.
- Nano 번들: `nano-mobilenet-crop-s44` (TensorRT FP16으로 카메라 서비스에서 동작 중)
- 가중치 sha256: `a8f9c28f…`

<!-- RESULTS:M1 -->
공통 기준 결과 (M1)

| 항목 | 값 |
|---|---|
| 기준 이름 | M1-mobilenet-crop-s44 |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.981 / 0.5% / 96.8% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.1% [0.0–0.6] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 45.0% [33.1–57.5] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.872 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 30 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 33.6% / 42.5% |
| τ (합성 validation FPR 5%) | 0.00912 |
| τ에서 N1 FPR / P1 Recall | 89.2% / 76.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.00828 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 12.4% / 90.4% · 90.1% |
| τ_NV에서 P1 Recall · 경보 클립 | 78.3% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 80.8% / 81.0% |
| 합성 test FPR / Recall @ τ 합성 | 6.4% / 97.7% |
| 합성 test FPR / Recall @ τ_NV | 7.1% / 97.7% |
| 파라미터 (검출기 포함) | 1.57M |
| ONNX 파일 크기 (검출기 포함) | 6 MB |
| Nano 프레임당 지연 p50 / p95 | 74 / 77 ms |
| Nano 검출 / 분류 p50 | 38 / 32 ms |
| Nano 처리량 | 13.40장/초 |
| Nano 프로세스 최대 RSS | 235 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 1868 MB |
| Nano CPU 최고 온도 | 30.5 °C |
| Nano 평균 전력 (측정 중 / 대기) | 4.41 / 1.43 W |
| Nano 프레임당 에너지 | 0.33 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## A1 · MobileNet + 대필 증강

- 실험 설명: [detector_motion_augmentation](../../experiments/detector_motion_augmentation/README.md)
- 설정: `configs/experiments/detector_motion_augmentation_mobilenet.json`과 `..._mobilenet_seeds.json`
- 학습 명령: `python -m camera_glasses.training.detector_motion_augmentation --config <설정> --runs <폴더>`
- seed 44, 45, 46을 학습했다. 번들은 seed 45다 (`runs/detector-motion-augmentation-mobilenet-seeds-20261204/mobilenet-s45`, 11번째 epoch).
- seed 선택에 문제가 있다.
  - s45와 s46의 validation macro-F1은 0.99133330과 0.99133324로 사실상 같다.
  - s46의 FPR(0.53%)이 s45(1.07%)보다 낮다.
  - 규칙의 취지대로라면 s46을 골랐어야 한다. 소수점 일곱째 자리의 차이로 s45가 골라졌다.
- 학습 전 가설: 대필의 증강으로 실제 오탐이 줄어든다.
- 과적합 판정: 세 seed 모두 과적합이다. 선택 epoch 뒤에 validation loss가 24–142% 올랐다.

<!-- RESULTS:A1 -->
공통 기준 결과 (A1)

| 항목 | 값 |
|---|---|
| 기준 이름 | A1-mobilenet-motion-aug |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.987 / 0.5% / 97.9% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 58.3% [45.7–69.9] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.977 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 30 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 54.4% / 61.1% |
| τ (합성 validation FPR 5%) | 0.00663 |
| τ에서 N1 FPR / P1 Recall | 32.3% / 80.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.00556 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 1.0% / 35.6% · 26.9% |
| τ_NV에서 P1 Recall · 경보 클립 | 81.7% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 77.6% / 87.6% |
| 합성 test FPR / Recall @ τ 합성 | 4.5% / 98.5% |
| 합성 test FPR / Recall @ τ_NV | 4.5% / 98.5% |
| 파라미터 (검출기 포함) | 1.57M |
| ONNX 파일 크기 (검출기 포함) | 6 MB |
| Nano 프레임당 지연 p50 / p95 | 75 / 86 ms |
| Nano 검출 / 분류 p50 | 38 / 33 ms |
| Nano 처리량 | 13.09장/초 |
| Nano 프로세스 최대 RSS | 236 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 1871 MB |
| Nano CPU 최고 온도 | 31.0 °C |
| Nano 평균 전력 (측정 중 / 대기) | 4.45 / 1.30 W |
| Nano 프레임당 에너지 | 0.34 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## Y1 · YOLOE 상자로 만든 영역에서 학습한 MobileNet

- 실험 설명: [glasses_box_crop](../../experiments/glasses_box_crop/README.md)
- 왜 만들었나: 배포 crop만 YOLOE로 바꾸자 기존 모델들의 재현율이 떨어졌다. 학습 입력도 YOLOE 영역으로 맞추면 회복되는지 확인했다.
- 캐시 생성: `python -m camera_glasses.data.yoloe_geometry_views --config configs/experiments/yoloe_geometry_views.json`
- 설정: `configs/experiments/yoloe_geometry_training_mobilenet.json`과 `..._mobilenet_seeds.json`
- 번들은 seed 45다 (`runs/yoloe-geometry-training-mobilenet-seeds-20261204/mobilenet-s45`, 9번째 epoch).
- 결과: 가설과 달리 실제 재현율이 17%로 가장 낮았다. 생성 영상에서는 거의 0%였다.

<!-- RESULTS:Y1 -->
공통 기준 결과 (Y1)

| 항목 | 값 |
|---|---|
| 기준 이름 | Y1-mobilenet-yoloe-geometry |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.996 / 0.3% / 99.5% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 16.7% [9.3–28.0] · 경보 클립 1/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.645 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 24 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 0.0% / 0.4% |
| τ (합성 validation FPR 5%) | 0.000119 |
| τ에서 N1 FPR / P1 Recall | 99.5% / 46.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 5.58e-05 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 1.0% / 99.9% · 99.1% |
| τ_NV에서 P1 Recall · 경보 클립 | 48.3% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 40.8% / 51.3% |
| 합성 test FPR / Recall @ τ 합성 | 5.5% / 100.0% |
| 합성 test FPR / Recall @ τ_NV | 6.5% / 100.0% |
| 파라미터 (검출기 포함) | 4.22M |
| ONNX 파일 크기 (검출기 포함) | 17 MB |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## C1 · YOLOE 영역 + 대필 증강

- 실험 설명: [yoloe_crop_motion_augmentation](../../experiments/yoloe_crop_motion_augmentation/README.md)
- 바꾼 점: Y1의 입력과 A1의 증강을 함께 썼다. 대필의 M0 레시피와 가장 가까운 조건이다.
- 설정: `configs/experiments/yoloe_crop_motion_augmentation_mobilenet.json`
- 번들은 seed 46이다 (`runs/yoloe-crop-motion-augmentation-mobilenet-20261204/mobilenet-s46`, 16번째 epoch).
- 합성 test는 계열 중 가장 높다(macro-F1 0.999). 실제 재현율은 35%였다.

<!-- RESULTS:C1 -->
공통 기준 결과 (C1)

| 항목 | 값 |
|---|---|
| 기준 이름 | C1-mobilenet-yoloe-motion-aug |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.999 / 0.0% / 99.7% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 35.0% [24.2–47.6] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.943 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 24 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 18.4% / 34.1% |
| τ (합성 validation FPR 5%) | 6.21e-05 |
| τ에서 N1 FPR / P1 Recall | 76.2% / 60.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 2.43e-05 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 1.0% / 93.6% · 93.8% |
| τ_NV에서 P1 Recall · 경보 클립 | 61.7% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 68.8% / 87.2% |
| 합성 test FPR / Recall @ τ 합성 | 3.7% / 100.0% |
| 합성 test FPR / Recall @ τ_NV | 5.1% / 100.0% |
| 파라미터 (검출기 포함) | 4.22M |
| ONNX 파일 크기 (검출기 포함) | 17 MB |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## 해석과 알려진 문제

- 합성 자료에서는 네 모델 모두 macro-F1이 0.98 이상이다. 실제 영상의 차이를 설명하지 못한다.
- τ는 0.00006–0.009다. τ를 실제 영상에 쓰면 N1 오탐이 32–100%가 된다.
- YuNet 계열은 정면 얼굴이 보이지 않으면 점수를 내지 않는다. N0, N1, P1에서 30장이 점수 없이 남았다.
- 모든 MobileNet 실행에서 train macro-F1이 1.0에 닿았다.
