# YOLOE 안경 영역과 crop 흔들기 증강을 함께 쓴 학습

## 원래 발표에서 이번 실험까지

기준 자료는 `AI임베디드시스템 중간발표 1조 ppt.pptx`이다.

- 출발점이 된 슬라이드와 원래 방법: 슬라이드 33과 38은 YOLOE로 안경을 찾는다. 그다음 잘라낸 영역을 분류한다.
- 원래 방법으로 해결하려던 문제: 슬라이드 12는 안경만 잘라야 작은 차이를 볼 수 있다고 했다.
- 이후 실험에서 실제로 확인한 한계와 근거: 아래 두 실험은 각각 한 가지만 바꿨다.
  - `experiments/glasses_box_crop`: crop의 출처만 YOLOE로 바꿨다.
  - `experiments/detector_motion_augmentation`: 학습 증강만 바꿨다.
- 이번에 바꾼 이유: 대필의 M0 레시피는 YOLOE crop과 증강을 함께 쓴다. 그 M0만 Nano 실시간 일반 안경에서 오탐이 0%였다. 그래서 두 변경을 함께 적용한 조건을 만든다.
- 원래 발표 이후에 새로 추가한 내용: 증강과 YOLOE 눈 위치 변환과 세 분류 모델(MobileNet, DINO, DETR)은 모두 발표 이후에 추가했다.

## 확인하려는 문제

Nano 실시간 일반 안경 998프레임에서 생기는 오탐을 줄이려고 한다.
이전 측정에서 경보 상태였던 시간의 비율은 다음과 같다.

| 모델 | 경보 상태 비율 |
|---|---:|
| DINO | 50% |
| DETR | 3% |
| 대필 M0 | 0% |

## 가설

실행 전 가설은 다음과 같다.
YOLOE 영역과 증강을 함께 쓰면 실시간 일반 안경의 경보가 두 단일 변경보다 더 줄어든다.
11개 클립의 카메라 안경 탐지는 유지된다.

## 비교 조건

- 기준 모델(한 가지만 바꾼 조건):
  - `runs/yoloe-geometry-training-{model}-20261203`
  - `runs/detector-motion-augmentation-{model}-20261203`
- 원래 모델: DINO max s42, DETR wide ROI s42, MobileNet crop s44
- 바꾼 방법: YOLOE에서 계산한 영역(`mobile-views-yoloe-v1`와 같은 계열의 캐시)으로 학습한다. 동시에 crop 흔들기와 motion blur를 넣는다.
  - crop 흔들기: 중심 ±5%, 크기 92–120%
  - motion blur: 확률 0.5, 커널은 crop 폭의 0.8–2.5%
- 동일하게 유지한 조건: 구조와 입력 크기와 optimizer와 schedule과 epoch와 선택 규칙과 임계값 0.5
- 데이터의 위치와 revision: `KTH03/camera-glasses-research-20261127` revision `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`
- 분할 방법과 제품의 중복 여부:
  - 인물 그룹 단위 7 : 1.5 : 1.5 분할을 쓴다.
  - 같은 제품이 여러 분할에 등장한다. 그래서 이 결과를 처음 보는 제품의 성능으로 해석하지 않는다.
- seed:
  - DINO 42, 43, 44
  - MobileNet 44, 45, 46
  - DETR 42 (한 epoch에 약 20분이 걸려서 seed를 하나만 쓴다)
- seed 선택: Nano 번들은 validation macro-F1이 가장 높은 seed로 만든다. 동률이면 validation FPR이 낮은 seed를 고른다. 테스트는 seed 선택에 쓰지 않는다.
- seed 잡음 비교: 두 단일 변경 조건에도 같은 seed를 추가했다.
  - `configs/experiments/yoloe_geometry_training_{dino,mobilenet}_seeds.json`
  - `configs/experiments/detector_motion_augmentation_{dino,mobilenet}_seeds.json`
- 설정 파일: `configs/experiments/yoloe_crop_motion_augmentation_{dino,mobilenet,detr}.json`

## 실행과 기록

- 실행 명령: `run_overnight_training_20261204.sh`와 `run_overnight_scoring_20261204.sh`(이 폴더)
- Git commit과 변경 여부: 45d9971, 변경 있음(커밋하지 않은 작업 트리)
- 실행 환경: RTX 5070 Ti, torch 2.11 (venv-qwen)
- 시작 시각과 종료 상태: 2026-12-04 00:00 KST 전후에 시작했다. 모든 학습은 03:24 KST에 completed로 끝났다. 채점은 05:56 KST에 끝났다.
- 비공개 산출물의 위치:
  - 학습 실행: 5070ti `/mnt/data/ai-glasses-research/runs/yoloe-crop-motion-augmentation-*-20261204`
  - 번들과 로그: `/mnt/data/ai-glasses-research/overnight-20261204/`
  - 프레임 로그: `/mnt/data/ai-glasses-research/model-comparison-20261203/frame-logs/`
- 과적합 판정과 W&B 기록: `python -m tools.reporting.training_diagnostics`의 결과를 `/mnt/data/ai-glasses-research/training-diagnostics-20261204/`에 쓴다.
  - W&B 위치: 로그인한 개인 entity의 `camera-glasses` 프로젝트(api.wandb.ai)
  - 올리는 것: 수치와 학습 곡선 그림만 올린다.
  - 올리지 않는 것: 얼굴 이미지, 예측 파일, 체크포인트
- 필수 로그를 검사한 결과: 학습 코드가 끝에서 `validate_run`을 실행한다. 이 실험의 7개 실행과 seed 비교용 8개 실행은 모두 valid였다.

과적합 판정 규칙은 결과를 보기 전에 정했다.
아래 세 조건 가운데 하나라도 맞으면 과적합으로 본다.
- validation loss가 최저점보다 10% 이상 올랐다. 그동안 train loss는 계속 내려갔다.
- 선택한 epoch에서 train macro-F1이 validation macro-F1보다 0.05 이상 높다.

아래 두 조건 가운데 하나라도 맞으면 미수렴으로 본다.
- 마지막 epoch의 train macro-F1이 0.95 미만이다.
- 마지막 1/4 구간에서도 validation loss가 5% 이상 내려가고 있었다.

## 결과와 해석

### 합성 validation (seed 평균 ± 표준편차, 임계값 0.5)

| 모델 | 조건 | seed 수 | macro-F1 | FPR | Recall |
|---|---|---:|---|---|---|
| MobileNet | 증강만 (A) | 3 | 0.9902 ± 0.0019 | 0.67 ± 0.35% | 98.7 ± 0.7% |
| MobileNet | YOLOE 영역만 (Y) | 3 | 0.9929 ± 0.0019 | 0.76 ± 0.28% | 99.3 ± 0.1% |
| MobileNet | 둘 다 (C) | 3 | 0.9967 ± 0.0007 | 0.58 ± 0.28% | 99.9 ± 0.2% |
| DINO | 증강만 (A) | 3 | 0.9522 ± 0.0046 | 1.78 ± 0.28% | 92.2 ± 1.1% |
| DINO | YOLOE 영역만 (Y) | 3 | 0.9584 ± 0.0045 | 2.98 ± 0.28% | 94.7 ± 1.2% |
| DINO | 둘 다 (C) | 3 | 0.9687 ± 0.0041 | 2.98 ± 0.50% | 96.7 ± 0.3% |
| DETR | 증강만 (A) | 1 | 0.7373 | 24.93% | 72.4% |
| DETR | YOLOE 영역만 (Y) | 1 | 0.9780 | 3.20% | 98.8% |
| DETR | 둘 다 (C) | 1 | 0.9540 | 3.87% | 94.7% |

관측: 합성 validation에서는 두 변경을 함께 쓴 조건(C)의 macro-F1이 MobileNet과 DINO에서 가장 높았다.
관측: 그 차이는 seed 표준편차의 두세 배 정도로 작다.
관측: DETR은 YuNet 영역에 증강을 넣었을 때 8 epoch 안에 수렴하지 않았다. YOLOE 영역에 증강을 넣었을 때는 수렴했다.

### 실제 영상 (2026-12-04 05:56 KST)

- 평가에 포함한 표본:
  - 11개 클립의 P1 카메라 안경 60프레임과 N0 일반 안경 105프레임
  - N1 Nano 실시간 일반 안경 998프레임
- 표본 전처리: 클립은 5 fps로 뽑았다.
- 다수결 규칙: 10장 중 7장이 0.5 이상이면 경보이다.
- Nano 번들: 각 조건에서 validation macro-F1이 가장 높은 seed로 만들었다.

| 모델 | FPR@0.5 | N1 실시간 FPR@0.5 | Recall@0.5 | 클립 다수결 탐지 | 오경보/분 |
|---|---:|---:|---:|---|---:|
| M1 MobileNet 원래 | 0.1% | 0.1% | 45.0% | 2/4 | 0 |
| A1 MobileNet 증강 | 0.0% | 0.0% | 58.3% | 2/4 | 0 |
| Y1 MobileNet YOLOE | 0.0% | 0.0% | 16.7% | 1/4 | 0 |
| C1 MobileNet 둘 다 | 0.0% | 0.0% | 35.0% | 2/4 | 0 |
| M3 DINO 원래 | 56.5% | 62.2% | 71.7% | 4/4 | 10.9 |
| A3 DINO 증강 | 70.4% | 77.8% | 76.7% | 4/4 | 7.34 |
| Y3 DINO YOLOE | 12.5% | 13.8% | 48.3% | 2/4 | 0.82 |
| C3 DINO 둘 다 | 40.0% | 44.1% | 55.0% | 2/4 | 5.98 |
| M2 DETR 원래 | 15.9% | 16.0% | 80.0% | 4/4 | 1.9 |
| Y2 DETR YOLOE | 0.0% | 0.0% | 48.3% | 2/4 | 0 |
| A2 DETR 증강 | 0.3% | 0.3% | 3.3% | 0/4 | 0 |
| C2 DETR 둘 다 | 0.3% | 0.0% | 61.7% | 2/4 | 0 |
| M0 대필 | 0.0% | 0.0% | 55.0% | 2/4 | 0 |

관측: 가설과 달리 두 변경을 함께 쓴 조건(C)은 실제 영상에서 가장 좋지 않았다.
관측: MobileNet에서는 증강만 넣은 A1의 Recall이 가장 높았다. 오탐은 모든 조건에서 0%였다.
관측: DINO에서는 YOLOE 영역만 쓴 Y3의 오탐이 가장 낮았다. 증강을 더한 C3에서는 오탐이 다시 늘었다.
관측: YOLOE 영역으로 학습하자 DINO와 DETR의 실시간 오탐이 크게 줄었다. 대신 클립 탐지는 4/4에서 2/4로 줄었다.
해석: 합성 validation의 순위가 실제 영상의 순위와 다르다. 합성 validation은 실제 영상과 분포가 다르다.
관측: DETR에서는 두 변경을 함께 쓴 C2가 가장 좋았다. 실시간 오탐은 0%이고 Recall은 61.7%였다.
관측: C2의 AUROC는 1.0이었다. 60개 양성 프레임 모두가 음성 프레임보다 높은 점수를 받았다.
관측: C2의 양성 점수가 0.5 아래에 일부 있었다. 그래서 0.5에서 Recall이 61.7%에 그쳤다.
관측: 증강만 넣은 A2는 실제 영상에서 거의 아무것도 잡지 못했다. AUROC는 0.53이었다.
해석: A2는 학습에서 미수렴으로 판정되었다. 실제 영상의 붕괴는 이 미수렴과 맞는다.
해석: 카메라 안경 표본이 4개 클립의 60프레임뿐이다. 그래서 Recall의 차이는 불확실하다.

전체 요약표(계획서 6-③ 형식): 5070ti `/mnt/data/ai-glasses-research/model-comparison-20261203/report-20261204/model-comparison.md`

### 과적합 판정

규칙은 위의 '실행과 기록'에 적었다.
도구는 `python -m tools.reporting.training_diagnostics`이다.
결과는 5070ti `/mnt/data/ai-glasses-research/training-diagnostics-20261204/`에 있다.
W&B에는 이 실험을 포함한 148개 실행을 올렸다. 업로드 오류는 없었다.

| 모델 | 조건 | 판정 (seed별) | 선택 epoch의 train−val F1 차이 | val loss 상승 |
|---|---|---|---|---|
| MobileNet | 증강만 (A) | 과적합 3/3 (2개는 미수렴도 함께) | 0.000–0.008 | 24–142% |
| MobileNet | YOLOE 영역만 (Y) | 적합 1, 과적합 2 | 0.006–0.009 | 6–49% |
| MobileNet | 둘 다 (C) | 과적합 3/3 (2개는 미수렴도 함께) | 0.002–0.004 | 15–49% |
| DINO | 증강만 (A) | 과적합 3/3 | 0.026–0.035 | 12–17% |
| DINO | YOLOE 영역만 (Y) | 적합 2, 과적합 1 | 0.030–0.046 | 2–17% |
| DINO | 둘 다 (C) | 적합 3/3 | 0.003–0.011 | 0–2% |
| DETR | 증강만 (A) | 미수렴 (마지막 train F1 0.711) | −0.027 | 0% |
| DETR | YOLOE 영역만 (Y) | 미수렴 (val loss가 끝까지 내려감) | 0.004 | 0% |
| DETR | 둘 다 (C) | 미수렴 (val loss가 끝까지 내려감) | −0.001 | 0% |

관측: DINO에서 두 변경을 함께 쓴 조건만 세 seed 모두 적합이었다.
관측: DINO C의 train−val 차이는 다른 두 조건의 약 1/4이었다.
관측: MobileNet은 모든 조건에서 train F1이 1.0에 닿았다. validation loss는 선택 epoch 뒤에 올랐다.
해석: 체크포인트는 validation macro-F1이 가장 높은 epoch에서 골랐다. 그래서 선택한 모델은 loss가 오르기 전 시점에 가깝다.
해석: MobileNet의 과적합은 확률의 확신도가 커지는 형태이다. 0.5에서의 F1은 거의 떨어지지 않았다.
해석: DETR은 8 epoch가 부족하다. epoch를 늘린 실행은 아직 없다.
해석: DINO C가 학습 곡선에서 가장 안정적이었다. 그래도 실제 영상의 오탐은 Y3보다 높았다. 학습 곡선의 안정성은 실제 영상의 오탐을 설명하지 못했다.

## 다음 실험으로 이어지는 질문

- 합성 validation의 순위가 실제 영상의 순위와 다르다. 실제 영상으로 된 별도의 검증 세트가 있어야 모델과 임계값을 고를 수 있다.
- C2는 실제 영상에서 양성과 음성을 완전히 나누었다. 실제 검증 세트에서 임계값을 다시 정하면 Recall이 오르는가?
  - 이 질문을 지금의 11개 클립과 N1으로 확인하면 평가 세트로 임계값을 고르게 된다. 그래서 새로 촬영한 실제 검증 클립이 필요하다.
- DETR은 YOLOE 영역에서도 8 epoch 안에 수렴하지 않았다. epoch를 늘리면 C2가 더 좋아지는가?
- DINO와 DETR은 YOLOE 영역으로 학습하자 실시간 오탐이 줄었다. 대신 07과 11 클립을 놓쳤다. 이 두 클립에서 YOLOE 박스가 카메라 부위를 잘라 내는가?
- DETR과 MobileNet은 seed 하나 또는 세 개로만 비교했다. C2의 결과가 seed에 따라 유지되는가?

## 실제 환경에서의 평가

- 실제 착용한 카메라 안경: pending
- 노트북 또는 USB 카메라: pending
- Jetson Nano 4GB: pending
- Nano에서 측정한 p50/p95 지연: pending
- 전체 RAM의 최대값: pending
- 30분 동안 동작한 결과: pending
