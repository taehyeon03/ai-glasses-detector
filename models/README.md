# 모델 목록과 공통 기준 결과

이 폴더는 팀이 만든 모델을 설명한다.
2026-12-04부터 모든 모델을 하나의 [공통 평가 기준](../experiments/model_comparison_plan/evaluation_standard.md)으로 채점한다.
과거 문서의 숫자는 평가 자료와 판정 규칙이 서로 달랐다.
그 차이는 공통 기준 문서의 2절에 정리했다.
2026-12-04 논의에서 정한 핵심은 [decisions_20261204.md](../experiments/model_comparison_plan/decisions_20261204.md)에 있다.
가중치(`.pt`, `.onnx`)는 Git에 올리지 않는다.

## 읽는 규칙 (사람과 LLM 모두)

- 모델끼리 비교할 때는 아래 "공통 기준 결과" 표와 각 카드의 `<!-- SECTION:COMMON -->` 부분의 숫자만 쓴다.
- 각 카드의 `<!-- SECTION:LEGACY -->` 아래 "과거 기록"은 다른 자료나 판정 규칙으로 낸 숫자다. 비교하거나 지금의 성능으로 인용하지 않는다.
- `RESULTS:ID`와 `OVERVIEW` 주석 표시 사이의 표는 `tools.reporting.model_card_results`가 만든다. 손으로 고치지 않는다.
- 표의 τ 열은 합성 validation으로 정한 값이다. 실제 일반 안경 검증 세트로 다시 정하는 규칙은 [evaluation_standard.md](../experiments/model_comparison_plan/evaluation_standard.md)의 1.7절에 있다.

## 모델 카드

| 폴더 | 만든 사람 | 들어 있는 모델 |
|---|---|---|
| [daepil_yoloe_mobileclip](daepil_yoloe_mobileclip/README.md) | 대필 | M0: YOLOE 안경 crop + MobileCLIP-S0 |
| [taehyeon_yoloe_clip_classifiers](taehyeon_yoloe_clip_classifiers/README.md) | 태현 | M0r(M0 재현), M5(crop 없음), M6(CLIP ViT-B/32), M6z(학습 없음) |
| [taehyeon_yolo11n_single_stage](taehyeon_yolo11n_single_stage/README.md) | 태현 | M4: YOLO11n 하나로 위치와 종류를 함께 판정 |
| [taehyeon_mobilenet_crop](taehyeon_mobilenet_crop/README.md) | 태현 | M1, A1, Y1, C1: MobileNetV3-Small |
| [taehyeon_detr_glasses](taehyeon_detr_glasses/README.md) | 태현 | M2, A2, Y2, C2: DETR ResNet-50 |
| [taehyeon_dinov2_regions](taehyeon_dinov2_regions/README.md) | 태현 | M3, A3, Y3, C3: DINOv2-Small 고정 특징 + 부위 헤드 |

ID의 뜻은 아래와 같다.

- M0–M6: 2026-12-03 모델 비교 계획의 모델이다.
- A: 기존 모델에 대필의 crop 흔들기와 motion blur를 더해 다시 학습했다.
- Y: 안경 영역을 YuNet 얼굴 기준점 대신 YOLOE 안경 상자로 만들어 다시 학습했다.
- C: Y의 영역과 A의 증강을 함께 썼다.
- 숫자 1은 MobileNet, 2는 DETR, 3은 DINO다.

## 공통 기준 결과 한눈에 보기

- 임계값은 0.5다. 경보는 최근 10장 중 7장 규칙이다.
- N0는 실제 일반 안경 105장이다. N1은 Nano 카메라의 일반 안경 998장이다. P1은 실제 카메라 안경 60장(클립 4개)이다.
- NV는 2026-12-04에 Nano로 새로 찍은 일반 안경 1,000장이다. NV는 τ와 후보 선택에 쓰는 검증 자료다. 최종 성능으로 인용하지 않는다.
- "생성 Recall"은 학습 데이터에 없는 사람(대필, 김찬영)의 생성 영상 재현율이다. 생성 영상은 실제 촬영이 아니다.
- 실제 카메라 안경은 60장뿐이다. 한 클립의 결과가 재현율을 크게 바꾼다.
- P1 Recall 옆의 괄호는 95% Wilson 구간이다. 프레임을 서로 독립으로 보고 계산했다. 실제 불확실성은 이보다 크다.
- Nano 값은 재측정(`nano-pipeline-benchmark-20261204-retry1`)의 값이다.
  - 카메라 서비스를 멈추고 ONNX Runtime CPU(모든 세션 4 스레드)로 잰 프레임당 지연이다.
  - `jetson_clocks`는 쓰지 않았다. 카메라와 화면 표시는 포함하지 않는다.

<!-- OVERVIEW -->
| ID | 모델 | 파라미터 | N0 FPR | N1 FPR · 경보 | NV FPR · 경보 | P1 Recall [95% 구간] · 경보 클립 | 생성 Recall (처음 보는 사람) | 합성 test F1 | Nano p50 | Nano 처리량 | Nano RSS | 설명 |
|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|
| M0 | 대필 YOLOE + MobileCLIP-S0 | 14.1M | 0.0% | 0.0% · 0 | 0.0% · 0 | 55.0% [42.5–66.9] · 2/4 | 56.2% | pending | 1082 ms | 0.90 | 426 MB | [카드](daepil_yoloe_mobileclip/README.md) |
| M0r | YOLOE + MobileCLIP-S0 (우리 재현) | 14.1M | 0.0% | 0.0% · 0 | 0.0% · 0 | 45.0% [33.1–57.5] · 2/4 | 82.7% | 0.997 | 1114 ms | 0.88 | 427 MB | [카드](taehyeon_yoloe_clip_classifiers/README.md) |
| M1 | YuNet + MobileNetV3-Small | 1.6M | 0.0% | 0.1% · 0 | 0.0% · 0 | 45.0% [33.1–57.5] · 2/4 | 42.5% | 0.981 | 74 ms | 13.40 | 235 MB | [카드](taehyeon_mobilenet_crop/README.md) |
| M2 | YuNet + DETR ResNet-50 | 41.6M | 14.3% | 16.0% · 7 | 3.0% · 0 | 80.0% [68.2–88.2] · 4/4 | 98.2% | 0.834 | 897 ms | 1.08 | 566 MB | [카드](taehyeon_detr_glasses/README.md) |
| M3 | YuNet + DINOv2-S 최대값 헤드 | 22.2M | 1.9% | 62.2% · 40 | 28.7% · 8 | 71.7% [59.2–81.5] · 4/4 | 94.2% | 0.971 | 1107 ms | 0.88 | 437 MB | [카드](taehyeon_dinov2_regions/README.md) |
| M4 | YOLO11n 단일 모델 | 2.6M | 0.0% | 0.3% · 0 | 0.0% · 0 | 80.0% [68.2–88.2] · 4/4 | 75.2% | 0.998 | 422 ms | 2.30 | 302 MB | [카드](taehyeon_yolo11n_single_stage/README.md) |
| M5 | MobileCLIP-S0, crop 없음 | pending | 0.0% | 0.0% · 0 | 0.0% · 0 | 18.3% [10.6–29.9] · 0/4 | 41.2% | 0.995 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_yoloe_clip_classifiers/README.md) |
| M6 | YOLOE + CLIP ViT-B/32 | 90.6M | 3.8% | 1.5% · 1 | 42.2% · 23 | 90.0% [79.9–95.3] · 4/4 | 90.7% | 0.965 | 949 ms | 1.03 | 900 MB | [카드](taehyeon_yoloe_clip_classifiers/README.md) |
| M6z | YOLOE + CLIP ViT-B/32 학습 없음 | pending | 0.0% | 39.6% · 20 | 0.0% · 0 | 38.3% [27.1–51.0] · 2/4 | 22.6% | 0.625 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_yoloe_clip_classifiers/README.md) |
| A1 | MobileNet + 대필 증강 | 1.6M | 0.0% | 0.0% · 0 | 0.0% · 0 | 58.3% [45.7–69.9] · 2/4 | 61.1% | 0.987 | 75 ms | 13.09 | 236 MB | [카드](taehyeon_mobilenet_crop/README.md) |
| A2 | DETR + 대필 증강 | 41.6M | 0.0% | 0.3% · 0 | 1.5% · 0 | 3.3% [0.9–11.4] · 0/4 | 18.6% | 0.755 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_detr_glasses/README.md) |
| A3 | DINO + 대필 증강 | 22.2M | 1.0% | 77.8% · 27 | 35.3% · 16 | 76.7% [64.6–85.6] · 4/4 | 94.7% | 0.977 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_dinov2_regions/README.md) |
| Y1 | YOLOE 영역 MobileNet | 4.2M | 0.0% | 0.0% · 0 | 0.0% · 0 | 16.7% [9.3–28.0] · 1/4 | 0.4% | 0.996 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_mobilenet_crop/README.md) |
| Y2 | YOLOE 영역 DETR | 44.3M | 0.0% | 0.0% · 0 | 0.0% · 0 | 48.3% [36.2–60.7] · 2/4 | 59.3% | 0.989 | 1448 ms | 0.67 | 625 MB | [카드](taehyeon_detr_glasses/README.md) |
| Y3 | YOLOE 영역 DINO | 24.8M | 0.0% | 13.8% · 3 | 5.9% · 0 | 48.3% [36.2–60.7] · 2/4 | 90.7% | 0.983 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_dinov2_regions/README.md) |
| C1 | YOLOE 영역 + 증강 MobileNet | 4.2M | 0.0% | 0.0% · 0 | 0.0% · 0 | 35.0% [24.2–47.6] · 2/4 | 34.1% | 0.999 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_mobilenet_crop/README.md) |
| C2 | YOLOE 영역 + 증강 DETR | 44.3M | 2.9% | 0.0% · 0 | 0.0% · 0 | 61.7% [49.0–72.9] · 2/4 | 44.7% | 0.965 | 1435 ms | 0.68 | 626 MB | [카드](taehyeon_detr_glasses/README.md) |
| C3 | YOLOE 영역 + 증강 DINO | 24.8M | 1.0% | 44.1% · 22 | 43.2% · 25 | 55.0% [42.5–66.9] · 2/4 | 96.9% | 0.980 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |  |  | [카드](taehyeon_dinov2_regions/README.md) |
<!-- /OVERVIEW -->

## 지금의 판단 (2026-12-04 20시, NV 반영)

**NV를 넣기 전의 판단 (2026-12-04 오후)**
- 오탐과 재현율을 함께 보면 M6이 가장 좋다고 봤다. 0.5에서 슬라이드 44의 목표(FPR 5% 이하, 재현율 90% 이상)를 함께 맞췄기 때문이다.
- 가볍고 빠른 쪽에서는 M4가 가장 좋다고 봤다.

**NV에서 확인한 문제**
- NV는 2026-12-04에 Nano로 새로 찍은 일반 안경 1,000장이다. 찍힌 사람은 김찬영이다. 김찬영은 학습 데이터에 없는 사람이다. N1과는 날, 세션, 사람이 모두 다르다.
- M6은 0.5에서 NV의 42.2%를 카메라 안경으로 판정했다. 경보는 23회 울렸고, 촬영 시간의 27%가 경보 상태였다.
- 같은 M6이 N1에서는 오탐 1.5%였다. NV는 학습 데이터에 없는 사람(김찬영)이다. 그래서 M6의 낮은 오탐은 사람과 세션이 바뀌면 유지되지 않았다.
- M4는 0.5에서 NV 0.0%, N1 0.3%였다. 두 세션 모두에서 경보가 0회였다. 실제 재현율은 80%다.
- DINO 계열(M3, A3, C3)은 NV에서도 오탐이 29–43%였다.
- MobileNet 계열과 M0, M0r은 NV에서도 오탐이 0%였다. 그러나 실제 카메라 안경을 절반 가까이 놓친다.

**지금의 판단**
- 지금 가장 균형이 좋은 후보는 M4다. 서로 다른 두 사람의 일반 안경 세션에서 경보가 없었고, 실제 재현율은 80%이며, Nano에서 422 ms로 가장 빠른 후보 중 하나다.
- M6은 재현율이 가장 높다. 그러나 일반 안경 세션에 따라 오탐이 크게 달라진다. 일반 안경 자료를 더 모으기 전에는 배포 후보로 쓰지 않는다.
- 이 판단은 NV를 검증 자료로 써서 내렸다. NV는 τ와 후보 선택에 쓰는 자료다. 그래서 NV의 숫자는 최종 성능으로 인용하지 않는다.

**τ_NV에서 확인한 문제**
- τ_NV는 모델마다 NV 오탐이 5%가 되도록 정했다.
- 많은 모델에서 τ_NV가 0.01 아래였다. 이런 모델은 N1에서 오탐이 13–90%로 커졌다.
- 그래서 한 세션으로 정한 τ는 다른 세션으로 옮겨지지 않았다. 지금은 주 판정을 0.5로 둔다.
- 결과 전체는 [nv-threshold.md](../experiments/model_comparison_plan/results/nv-threshold-20261204/nv-threshold.md)에 있다.
- 0.5, τ 합성, τ_NV를 합성 test와 실제 자료에 모두 적용한 교차표는 [threshold-domains.md](../experiments/model_comparison_plan/results/nv-threshold-20261204/threshold-domains.md)에 있다.

**남은 한계**
- 실제 카메라 안경은 클립 4개뿐이다. M6(90.0%, 구간 79.9–95.3)과 M4(80.0%, 구간 68.2–88.2)의 재현율 구간은 겹친다.
- 일반 안경 자료는 N1(한 사람)과 NV(김찬영) 두 세션뿐이다.
- NV와 생성 영상의 "처음 보는 사람"에 같은 사람(김찬영)이 있다. 그래서 τ_NV에서의 처음 보는 사람 재현율은 τ_NV와 완전히 독립이 아니다.
- M0r, M4, M6의 seed 43과 44 재학습 결과는 아직 반영하지 않았다.

## 수치를 다시 만드는 방법

1. 프레임 로그: `python -m tools.evaluation.score_comparison_frames` (모델 비교 계획 README 참고)
2. 생성 영상과 N1: `python -m tools.reporting.live_fpr_and_generated_recall`
3. 파라미터: `python -m tools.reporting.onnx_parameters`
4. Nano: `experiments/jetson_hardware/run_pipeline_benchmark_20261204_retry1.sh`와 `python -m tools.reporting.nano_pipeline_benchmark`
5. 위 결과를 `experiments/model_comparison_plan/results/common-standard-20261204.json`에 모은다.
6. 카드의 표 채우기: `python -m tools.reporting.model_card_results`

각 카드의 `<!-- RESULTS:ID -->` 사이의 표는 6번 도구가 쓴다. 손으로 고치지 않는다.
