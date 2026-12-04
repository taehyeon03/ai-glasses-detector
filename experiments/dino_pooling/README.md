# DINO 헤드의 최대값 집계를 평균과 상위 k 평균으로 바꾼 비교

## 원래 발표에서 이번 실험까지

- 출발점이 된 슬라이드와 원래 방법: 슬라이드 47은 DINOv2를 분류용 모델의 비교 대상으로 제시했다.
- 원래 방법으로 해결하려던 문제: 슬라이드 12는 카메라 구멍처럼 몇 픽셀뿐인 차이를 문제로 제시했다.
- 이후 실험에서 실제로 확인한 한계와 근거: Nano 실시간 영상에서 일반 안경을 200초 동안 보여 주었다. 이때 DINO max 헤드는 프레임의 62%에서 0.5 이상을 냈다.
- 이번에 바꾼 이유: max 헤드는 한 칸이 카메라 원형과 비슷하면 이미지 전체를 카메라 안경으로 판정한다. 이 구조가 오탐의 원인인지 확인하려고 했다.
- 원래 발표 이후에 새로 추가한 내용: 평균 원형 헤드와 평균 선형 헤드는 2026-11-30에 이미 학습했다. 상위 k 평균 헤드는 이번에 새로 추가했다.

## 확인하려는 문제

DINO의 오탐이 최대값 집계 때문인지 확인한다.

## 가설

실행 전 가설은 다음과 같았다.
상위 k개 칸의 평균은 여러 칸의 동의를 요구한다.
그래서 한 칸만 비슷한 일반 안경에서는 점수가 낮아질 것이다.

## 비교 조건

- 기준 모델: `runs/region-proof-controls-20261130/anatomical-s42` (max 원형 헤드)
- 바꾼 방법: 집계 방식만 바꿨다. 평균 원형과 평균 선형과 상위 k 평균(k = 4, 8, 16)을 비교했다.
- 동일하게 유지한 조건: 고정한 DINOv2-S 토큰 캐시와 해부학적 부위 배치와 학습 설정(15 epoch, lr 0.001, batch 64)
- 데이터의 위치와 revision: `KTH03/camera-glasses-research-20261127` revision `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`
- 분할 방법과 제품의 중복 여부: 인물 그룹 단위 분할이다. 같은 제품이 여러 분할에 등장한다.
- seed와 임계값: seed 42–46을 학습했다. 배포 비교에는 seed 42를 사용했다. 임계값은 0.5이다.
- 설정 파일: `configs/experiments/dino_topk_pooling.json`

## 실행과 기록

- 실행 명령: `python -m camera_glasses.training.stable_region_heads --config configs/experiments/dino_topk_pooling.json --runs /mnt/data/ai-glasses-research/runs/dino-topk-pooling-20261203`
- Git commit과 변경 여부: 45d9971, 변경 있음(커밋하지 않은 `TopKPrototype`)
- 실행 환경: RTX 5070 Ti, torch 2.11
- 시작 시각과 종료 상태: 2026-12-03 11:26 UTC에 completed로 끝났다. 15개 실행이 모두 끝났다.
- 비공개 산출물의 위치: 5070ti `/mnt/data/ai-glasses-research/runs/dino-topk-pooling-20261203`과 `clips11-eval-20261203/bundles/nano-dino-*`
- 공개할 결과의 위치: 이 문서

## 결과와 해석

합성 validation의 macro-F1(seed 5개 평균)은 다음과 같다.

| 헤드 | validation macro-F1 |
|---|---:|
| max (기준) | 0.941 |
| mean_prototype | 0.948 |
| mean_linear | 0.881 |
| top-4 | 0.948 |
| top-8 | 0.947 |
| top-16 | 0.952 |

같은 seed 42 번들로 11개 검증 클립과 Nano 실시간 일반 안경 998프레임을 채점했다.
경보 규칙은 최근 10장 중 7장 이상(다수결)이다.

| 헤드 | 11클립 다수결 | 실시간 일반 안경 0.5 이상 프레임 | 실시간 경보 상태 비율 |
|---|---|---:|---:|
| max | 4/4 탐지, 오경보 0/7 | 62% | 50% |
| mean_prototype | 4/4, 0/7 | 70% | 61% |
| mean_linear | 2/4, 0/7 (07, 11 놓침) | 45% | 24% |
| top-4 | 4/4, 0/7 | 85% | 86% |
| top-8 | 4/4, 0/7 | 69% | 56% |
| top-16 | 4/4, 0/7 | 81% | 81% |

관측: 원형 헤드 다섯 가지 중에서 실시간 오탐이 줄어든 집계는 없었다.
관측: 평균 선형 헤드만 경보 시간을 24%로 줄였다.
관측: 평균 선형 헤드는 카메라 안경 클립 두 개를 놓쳤다.
해석: 오탐의 주원인은 최대값 집계가 아니다.
해석: Nano 카메라 영상의 DINO 특징 자체가 카메라 원형 쪽으로 기울어 있다.
실시간 표본은 한 사람의 안경 한 개이다.
이 결과를 처음 보는 제품에 대한 성능으로 해석하지 않는다.

## 다음 실험으로 이어지는 질문

집계를 바꿔도 오탐이 남았다.
그래서 입력 쪽을 바꾸는 실험으로 넘어간다.
하나는 YOLOE crop이다(`experiments/glasses_box_crop`).
다른 하나는 crop 흔들기와 motion blur 증강이다(`experiments/detector_motion_augmentation`).

## 실제 환경에서의 평가

- 실제 착용한 카메라 안경: pending
- 노트북 또는 USB 카메라: pending
- Jetson Nano 4GB: 실시간 일반 안경 원본 프레임만 사용했다. 채점은 5070ti CPU에서 했다.
- Nano에서 측정한 p50/p95 지연: pending
- 전체 RAM의 최대값: pending
- 30분 동안 동작한 결과: pending
