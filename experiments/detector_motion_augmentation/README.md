# 대필 모델의 crop 흔들기와 motion blur 증강으로 세 모델을 다시 학습한 비교

## 원래 발표에서 이번 실험까지

- 출발점이 된 슬라이드와 원래 방법: 슬라이드 33과 38은 카메라 영상에서 안경을 잘라 분류하는 흐름을 제시했다.
- 원래 방법으로 해결하려던 문제: 슬라이드 12는 입실 검사대의 근접 영상에서 작은 차이를 보는 문제를 제시했다.
- 이후 실험에서 실제로 확인한 한계와 근거: Nano 실시간 일반 안경 998프레임에서 DINO는 62%, DETR은 16%의 프레임에서 0.5 이상을 냈다. 대필 모델은 0%였다.
- 이번에 바꾼 이유: 대필 모델은 학습할 때 crop 위치를 흔들고 motion blur를 넣었다. 우리 모델은 이미지마다 고정된 crop 하나로 학습했다.
- 원래 발표 이후에 새로 추가한 내용: 증강 자체가 새로 추가한 방법이다. 대필의 학습 코드(`eyewear-evidence.zip`)에서 값을 그대로 가져왔다.

## 확인하려는 문제

실시간 영상의 흔들림과 crop 위치 오차 때문에 생기는 오탐을 줄이려고 한다.

## 가설

실행 전 가설은 다음과 같았다.
같은 증강으로 학습하면 실시간 일반 안경의 오탐이 줄어들 것이다.
그리고 11개 클립의 카메라 안경 탐지는 유지될 것이다.

## 비교 조건

- 기준 모델: DINO max `runs/region-proof-controls-20261130/anatomical-s42`과 MobileNet `runs/mobile-evidence-20261127/mobilenet-roi_crop-s44`와 DETR `runs/detr-glasses-20261202`
- 바꾼 방법: 학습 증강만 바꿨다.
- crop 흔들기: ROI 중심을 crop 크기의 ±5% 안에서 옮겼다. 크기는 92–120% 사이에서 바꿨다. 랜드마크를 옮겨 모든 부위 영역을 함께 다시 계산했다.
- motion blur: 확률 0.5로 넣었다. 커널 길이는 crop 폭의 0.8–2.5%이고 3 이상의 홀수이다.
- DETR은 전체 이미지를 입력으로 받는다. 그래서 전체 이미지 창에 같은 흔들기를 적용했다. 기존의 좌우 반전 0.5는 유지했다.
- 동일하게 유지한 조건: 구조와 입력 크기와 optimizer와 schedule과 epoch와 seed와 체크포인트 선택 규칙
- train/validation/test 평가는 증강하지 않은 기존 캐시 입력을 사용한다.
- 데이터의 위치와 revision: `KTH03/camera-glasses-research-20261127` revision `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`
- seed와 임계값: DINO 42, MobileNet 44, DETR 42, 임계값 0.5
- 설정 파일: `configs/experiments/detector_motion_augmentation_{dino,mobilenet,detr}.json`

## 실행과 기록

- 실행 명령: `python -m camera_glasses.training.detector_motion_augmentation --config <설정> --runs /mnt/data/ai-glasses-research/runs/detector-motion-augmentation-<model>-20261203`
- Git commit과 변경 여부: 45d9971, 변경 있음
- 실행 환경: RTX 5070 Ti, torch 2.11 (venv-qwen)
- 첫 실행 `detector-motion-augmentation-dino-20261203`은 stopped로 남겼다. 1024px PNG를 매 epoch 디코딩해서 epoch당 약 25분이 걸렸다.
- 대신 `-retry1`은 증강이 닿을 수 있는 원본 영역만 한 번 잘라 캐시했다(`augmentation-sources-v1`). 이 실행은 epoch당 약 12초가 걸린다.
- 비공개 산출물의 위치: 5070ti `/mnt/data/ai-glasses-research/runs/detector-motion-augmentation-*`
- 필수 로그를 검사한 결과: completed인 세 실행은 모두 valid였다. stopped인 첫 DINO 실행은 검사 대상이 아니다.
- seed를 더한 실행: `runs/detector-motion-augmentation-{dino,mobilenet}-seeds-20261204` (DINO 43, 44, MobileNet 45, 46). 모두 valid였다.

## 결과와 해석

합성 validation은 seed 평균이다(임계값 0.5).
실제 영상은 validation macro-F1이 가장 높은 seed의 번들로 채점했다.
실제 영상의 표본은 11개 클립(카메라 안경 60프레임, 일반 안경 105프레임)과 N1 Nano 실시간 일반 안경 998프레임이다.

| 모델 | 조건 | val macro-F1 | val FPR | 실제 FPR@0.5 | N1 FPR@0.5 | 실제 Recall@0.5 | 클립 다수결 | 오경보/분 |
|---|---|---|---|---:|---:|---:|---|---:|
| MobileNet | 기존 (M1, s44) | — | — | 0.1% | 0.1% | 45.0% | 2/4 | 0 |
| MobileNet | 증강 (A1, s45) | 0.9902 ± 0.0019 | 0.67% | 0.0% | 0.0% | 58.3% | 2/4 | 0 |
| DINO | 기존 (M3, s42) | — | — | 56.5% | 62.2% | 71.7% | 4/4 | 10.9 |
| DINO | 증강 (A3, s42) | 0.9522 ± 0.0046 | 1.78% | 70.4% | 77.8% | 76.7% | 4/4 | 7.34 |
| DETR | 기존 (M2, s42) | — | — | 15.9% | 16.0% | 80.0% | 4/4 | 1.9 |
| DETR | 증강 (A2, s42) | 0.7373 | 24.93% | 0.3% | 0.3% | 3.3% | 0/4 | 0 |

관측: MobileNet은 증강 뒤에 실제 Recall이 45.0%에서 58.3%로 올랐다. 오탐은 0%를 유지했다.
관측: DINO는 증강 뒤에 실시간 일반 안경의 오탐이 오히려 늘었다.
관측: DETR은 증강을 넣자 8 epoch 안에 수렴하지 않았다. 마지막 train macro-F1은 0.711이었다.
관측: DETR A2의 실제 영상 오탐 0.3%는 거의 모든 입력을 일반 안경으로 판정한 결과이다. Recall은 3.3%였다.
해석: 가설과 달리 증강만으로는 DINO의 실시간 오탐이 줄지 않았다.
해석: 증강 효과는 모델마다 반대였다. 대필 M0의 0% 오탐을 증강만으로 설명할 수 없다.

과적합 판정(`tools.reporting.training_diagnostics`):
- MobileNet 세 seed는 모두 과적합이었다. 선택 epoch 뒤에 validation loss가 24–142% 올랐다.
- DINO 세 seed도 모두 과적합이었다. validation loss가 12–17% 올랐다.
- DETR은 미수렴이었다.
- 상세 결과: 5070ti `/mnt/data/ai-glasses-research/training-diagnostics-20261204/`, W&B 개인 entity의 `camera-glasses` 프로젝트

## 다음 실험으로 이어지는 질문

대필 모델은 증강과 YOLOE crop을 함께 쓴다.
두 변경을 함께 쓰면 결과가 달라지는지 `experiments/yoloe_crop_motion_augmentation`에서 확인했다.
DETR에 증강을 넣으려면 epoch를 늘려야 하는지 확인해야 한다.

## 실제 환경에서의 평가

- 실제 착용한 카메라 안경: pending
- Jetson Nano 4GB: pending
- Nano에서 측정한 p50/p95 지연: pending
- 전체 RAM의 최대값: pending
- 30분 동안 동작한 결과: pending
