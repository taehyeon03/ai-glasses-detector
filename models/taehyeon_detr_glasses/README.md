# 태현 DETR 최고 모델 · DETR ResNet-50 안경 위치·종류 예측 + 2배 확대 입력

> 실행 ID: `detr-glasses-20261202` (seed 42, 8 epoch, 검증 macro-F1로 8번째 epoch 선택)
> 최고 입력 조건: **안경 영역의 폭과 높이를 두 배로 넓혀서 확대 (zoom2)**

## 왜 이 버전인가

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

## 구성

- `facebook/detr-resnet-50` 공식 가중치에서 미세조정, query 100개, 입력 320 letterbox
- 자동 얼굴 좌표로 만든 안경 박스로 약하게 감독 (사람이 확인한 박스 아님)
- 가장 높은 전경 확률의 query로 일반/카메라 안경을 판정, 임계값 0.5
- 영상: 초당 5장, 2초 구간, EMA alpha 0.3

## 코드와 설정

| 역할 | 위치 |
| --- | --- |
| 모델 | `camera_glasses/models/glasses_detr.py` |
| 학습 설정 | [glasses_detr.json](../../configs/experiments/glasses_detr.json) |
| 자체 영상 평가 (zoom2) | [owned_binary_detr_zoom.json](../../configs/experiments/owned_binary_detr_zoom.json) |
| zoom2 부위 가림 검증 | [owned_binary_detr_zoom2_evidence.json](../../configs/experiments/owned_binary_detr_zoom2_evidence.json) |
| 결과 기록 | [experiments/glasses_localization/results](../../experiments/glasses_localization/results) |

전체 설명과 한계는 [glasses_localization 실험](../../experiments/glasses_localization/README.md)에 있습니다.

## 가중치 위치

가중치는 Git에 없습니다.
학습 PC의 `/mnt/data/ai-glasses-research/runs/detr-glasses-20261202/checkpoint.pt`입니다.
Nano용 ONNX 변환은 아직 없습니다.
