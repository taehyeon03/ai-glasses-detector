# 세 가지 평가 자료의 공통 결과

[발표 자료 목차](README.md) · [모델 이름](model-names.md) · [안경 부품 검출기를 붙인 평가](camera-part-evaluation.md)

아래 세 자료의 성능표와 하드웨어 표는 기본 모델만 실행한 결과다.
안경 부품 YOLO11n(L1)을 추가한 수치는 별도 결합 표에서 확인할 수 있다.
대필 모델의 합성 test와 부위 결합 MobileNet의 세 평가 및 누락됐던 L1 결합은 [추가 평가](additional-evaluation.md)에 정리했다.

## 1. 합성 이미지 10,000장 데이터셋

학습 7,000장과 검증 1,500장 및 고정 test 1,500장으로 나눴다.
아래 F1의 평가 대상은 고정 test다.
인물 그룹은 분할했다.
같은 안경 제품이 여러 분할에 등장한다.
검증에서 선택한 체크포인트를 평가했다.

| 모델 | test Macro-F1 | 카메라 재현율 | 일반 안경 오탐률 |
| --- | ---: | ---: | ---: |
| 대필의 YOLOE + MobileCLIP | 미평가 | 미평가 | 미평가 |
| 안경 영역 MobileNet | 0.9813 | 96.8% | 0.5% |
| 넓은 안경 영역 DETR | 0.8344 | 87.7% | 20.8% |
| 세 부위 DINOv2 (최댓값) | 0.9707 | 95.6% | 1.5% |
| 전체 화면 YOLO11n | 0.9980 | 99.7% | 0.1% |
| 전체 화면 MobileCLIP | 0.9953 | 99.6% | 0.5% |
| YOLOE + CLIP ViT-B/32 | 0.9647 | 98.0% | 5.1% |

[합성 이미지 test 수치 원본](../../experiments/model_comparison_plan/results/common-standard-20261204.json)

## 2. 카메라로 직접 촬영한 안경 영상

팀이 찍고 승인 기록을 확인한 카메라 안경 영상 3편에서 45프레임을 사용했다.
일반 안경 영상 N0는 7편의 105프레임이다.
Nano로 촬영한 일반 안경 N1은 998프레임이다.
모델은 저장된 프레임의 0.5 판정으로 비교했다.
프레임에서 점수가 없으면 음성으로 셌다.
NV 일반 안경 1,000프레임은 문턱을 고르는 검증 자료다.

이전 60프레임 표에는 승인되지 않은 원본에서 나온 클립 11의 15프레임이 들어 있었다.
아래는 원본 해시와 승인 목록을 대조한 뒤 허가된 점수만 다시 집계한 값이다.
기존 실행의 산출물은 이력을 위해 남긴다.


| 모델 | P1 카메라 정탐 | N0 일반 오탐 | N1 Nano 일반 오탐 |
| --- | ---: | ---: | ---: |
| 대필의 YOLOE + MobileCLIP | 28/45 (62.2%) | 0/105 (0.0%) | 0/998 (0.0%) |
| 안경 영역 MobileNet | 25/45 (55.6%) | 0/105 (0.0%) | 1/998 (0.1%) |
| 넓은 안경 영역 DETR | 39/45 (86.7%) | 15/105 (14.3%) | 160/998 (16.0%) |
| 세 부위 DINOv2 (최댓값) | 36/45 (80.0%) | 2/105 (1.9%) | 621/998 (62.2%) |
| 전체 화면 YOLO11n | 38/45 (84.4%) | 0/105 (0.0%) | 3/998 (0.3%) |
| 전체 화면 MobileCLIP | 7/45 (15.6%) | 0/105 (0.0%) | 0/998 (0.0%) |
| YOLOE + CLIP ViT-B/32 | 45/45 (100.0%) | 4/105 (3.8%) | 15/998 (1.5%) |

[승인된 원본과 재집계 수치](data/approved-real-replay.json) · [영상 승인 목록](../../data_manifests/video/approved_sources_20261202.json) · [공통 평가 설계](../../experiments/model_comparison_plan/evaluation_standard.md)

## 3. Seedance로 생성한 착용 영상 40편

카메라 안경과 일반 안경이 각각 20편이다.
각 영상의 같은 2초에서 10프레임을 사용했다.
같은 모델의 원본과 Nano 공간 재현본을 7/10 투표로 비교했다.
지표의 단위는 영상이다.


| 모델 | 원본 Macro-F1 | Nano 공간 재현 Macro-F1 |
| --- | ---: | ---: |
| 대필의 YOLOE + MobileCLIP | 0.733 | 0.601 |
| 안경 영역 MobileNet | 0.564 | 0.564 |
| 넓은 안경 영역 DETR | 0.710 | 0.716 |
| 세 부위 DINOv2 (최댓값) | 1.000 | 0.774 |
| 전체 화면 YOLO11n | 0.873 | 0.481 |
| 전체 화면 MobileCLIP | 0.564 | 0.333 |
| YOLOE + CLIP ViT-B/32 | 0.822 | 0.771 |

학습 제품으로 지정한 32편과 팀이 OOD로 지정한 8편을 함께 비교했다.
Meizu StarV Snap과 Ray-Ban RB5228은 공개 학습 목록에 같은 이름이 없다.
8편은 클래스당 한 제품을 네 명이 착용한 사례다.
공개 목록의 대조를 각 모델의 사전학습 자료까지 추적한 검증으로 해석하지 않는다.
Nano 재현은 해상도와 얼굴 크기를 맞춘 조건이다.
색과 센서 노이즈 및 블러의 영향은 남아 있다.

[L1을 모델별로 붙인 40편 비교](../../experiments/seedance_part_evaluation/results/results.md)에는 기본 모델과 OR 및 다른 결합 방식의 영상 단위 점수가 있다.

[40편의 전체 결과와 혼동행렬](../../experiments/video_quality_evaluation/results/results.md) · [공개 학습 제품 목록](../../data_manifests/video/training_products_20261127.json) · [클립 목록](../../experiments/video_quality_evaluation/clip-manifest.json)

## 별도 하드웨어 측정

Nano 보드의 FPS와 RAM 및 지연은 영상 정확도와 따로 읽는다.
기존 CPU 실측에서 MobileNet은 13.40 FPS였다.
L1 결합의 실측 값은 아래 기존 표에 없다.

[최신 Nano CPU·GPU 비교](nano-gpu-results.md) · [기존 Nano CPU 벤치마크](../../experiments/model_comparison_plan/results/common-standard-20261204.json)
