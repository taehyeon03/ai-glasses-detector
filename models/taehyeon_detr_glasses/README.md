# 태현 · DETR ResNet-50 안경 분류 (모델 비교의 M2, A2, Y2, C2)

> **이 문서를 읽는 규칙**
> - 문서는 `<!-- SECTION:COMMON -->` 표시가 있는 "공통 기준" 부분과 `<!-- SECTION:LEGACY -->` 표시가 있는 "과거 기록" 부분으로 나뉜다.
> - 다른 모델과 비교할 때는 "공통 기준" 부분의 숫자만 쓴다.
> - "과거 기록" 부분의 숫자는 다른 평가 자료나 다른 판정 규칙으로 낸 값이다. 이 숫자를 다른 모델의 숫자와 비교하지 않는다.
> - "과거 기록" 부분의 숫자를 지금의 성능으로 인용하지 않는다.
> - 공통 기준은 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)에 있다.

<!-- SECTION:COMMON -->
## 모델 비교에 쓴 DETR 변형 (M2, A2, Y2, C2)

이 절은 2026-12-04에 추가했다.
아래 "과거 기록"의 숫자는 정면 7구간과 EMA로 낸 과거 기준이다.
아래 숫자는 [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)으로 다시 채점한 결과다.

### 공통 구조

1. YuNet 얼굴 기준점(M2, A2) 또는 YOLOE 상자의 추정 눈 위치(Y2, C2)로 안경 영역을 만든다.
2. 안경 영역의 폭과 높이를 두 배로 넓혀 자른다. 번들의 `roi_expansion`은 2.0이다. 아래 "과거 기록"의 zoom2와 같은 입력이다.
3. 자른 이미지를 320×320 letterbox로 바꾼다.
4. DETR(ResNet-50, query 100개)이 query마다 클래스 확률과 상자를 낸다.
5. 전경 확률이 가장 높은 query의 `camera / (camera + ordinary)`가 점수다.
6. 정규화는 ONNX 그래프 안에 있다. opset은 13이다.
7. 파라미터는 YuNet이나 YOLOE를 포함해 약 41.6–44.3M이다.

### 공통 학습 설정

| 항목 | 값 |
|---|---|
| 시작 가중치 | `facebook/detr-resnet-50` revision `1d5f47bd` |
| 학습 입력 | 전체 사진을 320 letterbox로 바꾼 입력 |
| 상자 정답 | 사람이 그린 상자가 아니다. 자동 안경 ROI로 약하게 감독한다. |
| optimizer | AdamW, lr 1e-4, backbone lr 1e-5, weight decay 1e-4 |
| scheduler | StepLR (6 epoch마다 0.1배) |
| epoch | 8 |
| batch | 16, bfloat16 |
| 기본 증강 | 좌우 반전 0.5 (상자도 함께 반전) |
| 체크포인트 선택 | validation macro-F1 최고 epoch. 동률이면 FPR, 그다음 분류 loss |
| seed | 42 하나 (한 epoch에 약 20분이 걸린다) |

학습 입력은 전체 사진이다.
배포 입력은 안경 영역을 두 배로 넓힌 crop이다.
그래서 학습과 배포의 입력 배율이 다르다.
이 차이가 성능에 주는 영향은 따로 재지 않았다.

### 변형별 차이

| ID | 영역을 만드는 방법 | 학습 증강 | 실행 (5070ti `runs/`) | 선택 epoch |
|---|---|---|---|---:|
| M2 | YuNet | 좌우 반전 | `detr-glasses-20261202` | 8 |
| A2 | YuNet | + crop 흔들기, motion blur | `detector-motion-augmentation-detr-20261203/detr-s42` | 8 |
| Y2 | YOLOE 추정 눈 위치 | 좌우 반전 | `yoloe-geometry-training-detr-20261203/detr-s42` | 8 |
| C2 | YOLOE 추정 눈 위치 | + crop 흔들기, motion blur | `yoloe-crop-motion-augmentation-detr-20261204/detr-s42` | 8 |

네 실행 모두 마지막 epoch가 골라졌다.
더 학습하면 성능이 오를 수 있다.

### M2 · 기준 DETR

- Nano 번들: `nano-detr-wide-roi-s42`
- 결과: 실제 재현율은 80%로 높다. N0와 N1에서 오탐이 14–16%다.
- 합성 test macro-F1은 0.834로 비교한 모델 중 낮은 편이다.

<!-- RESULTS:M2 -->
공통 기준 결과 (M2)

| 항목 | 값 |
|---|---|
| 기준 이름 | M2-detr-wide-roi-s42 |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.834 / 20.8% / 87.7% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 14.3% [8.9–22.2] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 16.0% [13.9–18.4] · 경보 7회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 80.0% [68.2–88.2] · 경보 클립 4/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.983 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 30 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 100.0% / 98.2% |
| τ (합성 validation FPR 5%) | 0.82 |
| τ에서 N1 FPR / P1 Recall | 0.3% / 46.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 3.0% [2.1–4.3] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.471 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 17.1% / 22.8% · 10.4% |
| τ_NV에서 P1 Recall · 경보 클립 | 83.3% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 100.0% / 99.1% |
| 합성 test FPR / Recall @ τ 합성 | 1.5% / 22.1% |
| 합성 test FPR / Recall @ τ_NV | 23.7% / 91.1% |
| 파라미터 (검출기 포함) | 41.61M |
| ONNX 파일 크기 (검출기 포함) | 167 MB |
| Nano 프레임당 지연 p50 / p95 | 897 / 1144 ms |
| Nano 검출 / 분류 p50 | 37 / 853 ms |
| Nano 처리량 | 1.08장/초 |
| Nano 프로세스 최대 RSS | 566 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 1990 MB |
| Nano CPU 최고 온도 | 36.5 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.43 / 1.31 W |
| Nano 프레임당 에너지 | 5.02 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

### A2 · DETR + 대필 증강

- 실험 설명: [detector_motion_augmentation](../../experiments/detector_motion_augmentation/README.md)
- 결과: 실제 재현율이 3%로 무너졌다. 실제 AUROC는 0.528이다.
- 합성 validation macro-F1도 0.737로 낮다. 이 조건의 학습은 실패로 본다.

<!-- RESULTS:A2 -->
공통 기준 결과 (A2)

| 항목 | 값 |
|---|---|
| 기준 이름 | A2-detr-motion-aug |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.755 / 26.3% / 77.2% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.3% [0.1–0.9] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 3.3% [0.9–11.4] · 경보 클립 0/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.528 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 30 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 14.4% / 18.6% |
| τ (합성 validation FPR 5%) | 0.498 |
| τ에서 N1 FPR / P1 Recall | 0.3% / 3.3% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 1.5% [0.9–2.5] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.48 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 1.0% / 0.8% · 0.0% |
| τ_NV에서 P1 Recall · 경보 클립 | 6.7% · 0/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 25.6% / 35.0% |
| 합성 test FPR / Recall @ τ 합성 | 26.3% / 77.2% |
| 합성 test FPR / Recall @ τ_NV | 39.9% / 86.1% |
| 파라미터 (검출기 포함) | 41.61M |
| ONNX 파일 크기 (검출기 포함) | 167 MB |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

### Y2 · YOLOE 영역에서 학습한 DETR

- 실험 설명: [glasses_box_crop](../../experiments/glasses_box_crop/README.md)
- 결과: 오탐은 0%다. 실제 재현율은 48%다. 실제 AUROC는 0.989로 높다.
- 해석: 점수의 순서는 좋지만 0.5가 높은 임계값이다.

<!-- RESULTS:Y2 -->
공통 기준 결과 (Y2)

| 항목 | 값 |
|---|---|
| 기준 이름 | Y2-detr-yoloe-geometry |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.989 / 1.3% / 99.2% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 48.3% [36.2–60.7] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.989 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 24 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 52.8% / 59.3% |
| τ (합성 validation FPR 5%) | 0.19 |
| τ에서 N1 FPR / P1 Recall | 0.0% / 48.3% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.00483 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 18.1% / 38.6% · 29.9% |
| τ_NV에서 P1 Recall · 경보 클립 | 63.3% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 100.0% / 96.9% |
| 합성 test FPR / Recall @ τ 합성 | 2.3% / 99.9% |
| 합성 test FPR / Recall @ τ_NV | 37.7% / 100.0% |
| 파라미터 (검출기 포함) | 44.26M |
| ONNX 파일 크기 (검출기 포함) | 178 MB |
| Nano 프레임당 지연 p50 / p95 | 1448 / 1831 ms |
| Nano 검출 / 분류 p50 | 568 / 873 ms |
| Nano 처리량 | 0.67장/초 |
| Nano 프로세스 최대 RSS | 625 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 2089 MB |
| Nano CPU 최고 온도 | 38.0 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.49 / 1.46 W |
| Nano 프레임당 에너지 | 8.25 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

### C2 · YOLOE 영역 + 대필 증강 DETR

- 실험 설명: [yoloe_crop_motion_augmentation](../../experiments/yoloe_crop_motion_augmentation/README.md)
- 결과: N1 오탐은 0%다. 실제 재현율은 62%다. 실제 AUROC는 1.0이다.
- N0에서는 105장 중 3장이 오탐이었다(2.9%).
- 처음 보는 사람의 생성 영상에서는 재현율이 45%로 낮았다.

<!-- RESULTS:C2 -->
공통 기준 결과 (C2)

| 항목 | 값 |
|---|---|
| 기준 이름 | C2-detr-yoloe-motion-aug |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.965 / 1.6% / 94.7% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 2.9% [1.0–8.1] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 61.7% [49.0–72.9] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 1.000 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 24 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 65.6% / 44.7% |
| τ (합성 validation FPR 5%) | 0.607 |
| τ에서 N1 FPR / P1 Recall | 0.0% / 60.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.0502 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 12.4% / 6.1% · 1.1% |
| τ_NV에서 P1 Recall · 경보 클립 | 63.3% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 97.6% / 85.0% |
| 합성 test FPR / Recall @ τ 합성 | 1.6% / 90.3% |
| 합성 test FPR / Recall @ τ_NV | 13.1% / 100.0% |
| 파라미터 (검출기 포함) | 44.26M |
| ONNX 파일 크기 (검출기 포함) | 178 MB |
| Nano 프레임당 지연 p50 / p95 | 1435 / 1768 ms |
| Nano 검출 / 분류 p50 | 571 / 859 ms |
| Nano 처리량 | 0.68장/초 |
| Nano 프로세스 최대 RSS | 626 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 2083 MB |
| Nano CPU 최고 온도 | 38.0 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.52 / 1.32 W |
| Nano 프레임당 에너지 | 8.12 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

<!-- SECTION:LEGACY -->
## 과거 기록 (공통 기준 이전 · 다른 모델과 비교하지 않는다)

이 부분은 2026-12-04 이전의 기록이다.
여기의 숫자는 공통 기준과 다른 평가 자료나 판정 규칙으로 냈다.
어떤 기준이 달랐는지는 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)의 2절에 있다.
실행 ID와 해시와 명령은 기록 그대로 둔다.

과거 기록의 대표 실행은 `detr-glasses-20261202`이다. 공통 기준의 M2 번들(`nano-detr-wide-roi-s42`)은 이 실행을 zoom2 입력으로 내보낸 것이다.

> 실행 ID: `detr-glasses-20261202` (seed 42, 8 epoch, 검증 macro-F1로 8번째 epoch 선택)
> 최고 입력 조건: **안경 영역의 폭과 높이를 두 배로 넓혀서 확대 (zoom2)**

### 왜 이 버전인가

DETR은 한 번 학습했고, 같은 가중치에 입력 방식만 바꿔 세 가지를 비교했습니다.
직접 촬영하고 사용 허가를 확인한 정면 7구간(카메라 4 · 일반 3)에서 zoom2가 가장 좋았습니다.

| 입력 조건 | macro-F1 | 일반 오탐 | 카메라 미탐 |
| --- | ---: | ---: | ---: |
| 전체 화면 | 85.71% | 0/3 | 1/4 |
| 추정한 안경 영역만 확대 (zoom1) | 70.83% | 1/3 | 1/4 |
| **안경 영역 2배 확대 (zoom2, 대표)** | **100.00%** | 0/3 | 0/4 |

합성 테스트 1,500장: macro-F1 83.44%, 정확도 83.47%, 혼동행렬 `[[594, 156], [92, 658]]`.

주의: 7구간은 작은 개발용 표본이고, zoom2는 앞선 결과를 본 뒤 추가한 조건입니다.
독립 최종 평가와 Nano 실측은 아직 하지 않았습니다.

### 구성

- `facebook/detr-resnet-50` 공식 가중치에서 미세조정, query 100개, 입력 320 letterbox
- 자동 얼굴 좌표로 만든 안경 박스로 약하게 감독 (사람이 확인한 박스 아님)
- 가장 높은 전경 확률의 query로 일반/카메라 안경을 판정, 임계값 0.5
- 영상: 초당 5장, 2초 구간, EMA alpha 0.3

### 코드와 설정

| 역할 | 위치 |
| --- | --- |
| 모델 | `camera_glasses/models/glasses_detr.py` |
| 학습 설정 | [glasses_detr.json](../../configs/experiments/glasses_detr.json) |
| 자체 영상 평가 (zoom2) | [owned_binary_detr_zoom.json](../../configs/experiments/owned_binary_detr_zoom.json) |
| zoom2 부위 가림 검증 | [owned_binary_detr_zoom2_evidence.json](../../configs/experiments/owned_binary_detr_zoom2_evidence.json) |
| 결과 기록 | [experiments/glasses_localization/results](../../experiments/glasses_localization/results) |

전체 설명과 한계는 [glasses_localization 실험](../../experiments/glasses_localization/README.md)에 있습니다.

### 가중치 위치

가중치는 Git에 없습니다.
학습 PC의 `/mnt/data/ai-glasses-research/runs/detr-glasses-20261202/checkpoint.pt`입니다.
Nano용 ONNX 변환은 아직 없습니다.
