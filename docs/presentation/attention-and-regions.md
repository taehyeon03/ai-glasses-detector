# 어텐션 맵과 실제로 중요한 영역

[발표 자료 목차](README.md)

## 기존 그림은 어떻게 만들었나

**DINOv2**는 마지막 인코더 층에서 CLS 토큰이 이미지 패치를 참조한 가중치를 꺼냈다.
헤드마다 나온 가중치를 평균했다.
패치 배열을 2차원 격자로 복원한 뒤 원래 입력 크기로 확대했다.
전체 crop과 왼쪽 외측 및 눈 사이와 오른쪽 외측에 이를 따로 적용했다.
부위 최대값 모델에서 국소 입력이 유효하면 전역 지도는 보조 설명이다.

**DETR**은 최종 이벤트에 사용된 객체 쿼리를 골랐다.
마지막 디코더 층에서 그 쿼리가 이미지의 어느 위치를 참조했는지 교차 어텐션으로 표시했다.
패딩을 포함한 320 입력 좌표에 값을 배치했다.
그림의 위아래 단색 띠에는 유효 이미지가 들어 있지 않다.

각 지도는 자체 범위로 정규화했다.
따뜻한 색은 해당 지도 안에서 상대적으로 큰 값을 뜻한다.
두 모델이나 두 장의 빨간색 강도를 직접 비교할 수 없다.
이 그림이 사용하는 모델과 입력은 [경량화 실험의 원본 어텐션 절](../../experiments/jetson_model_compression/README.md#원본-어텐션)에 기록되어 있다.
클래스 점수에 대한 Integrated Gradients와 경로 적분의 완결성 확인은 [초기 DINO 프로브](../experiments/dino-vits16-probe-20261127.md)에 따로 정리했다.

## 그림에서 보인 것

학습 이미지 네 장을 한 장에 모았다.
Xiaomi와 Oakley Meta HSTN은 카메라 안경의 예시다.
CARIN과 Oakley Eye Jacket Redux는 일반 안경의 예시다.
DINOv2의 지도는 일부 테두리나 힌지 주변을 강조했다.
같은 지도에서 주변 피부나 crop 가장자리도 강조되는 사례가 있었다.
DETR의 예시는 양쪽 눈 주변과 안경 영역에 비교적 넓게 반응했다.
정량적인 위치 일치율은 이 네 장에서 측정하지 않았다.

실제 합성 얼굴을 덧씌운 파일 이름은 `dino-detr-training-attention-ppt.png`다.
연구 PC의 `~/.local/share/ai-glasses-models/train-attention-20261203-XvI9qs/`에 보관했다.
기존 그림에서 클래스별로 두 장을 골라 보여준다.
공개 자료에는 아래의 얼굴 없는 집계 그림을 쓸 수 있다.

## 부위 가림 결과

| 실험 | 발표할 수 있는 결과 | 확인 기준 |
| --- | --- | --- |
| DINO 정면의 영역 비교 | 카메라 4장에서 큰 가림을 쓰면 최대값 모델의 평균 점수 감소는 왼쪽 외측 +1.93 pp, 눈 사이 +6.52 pp, 오른쪽 외측 −1.48 pp였다. | 자세가 미확인인 10장에서는 같은 모델의 오른쪽 외측 평균이 가장 컸다. [정면과 다른 자료의 대조](../../experiments/feature_importance_validation/README.md) |
| 촬영용 렌즈 후보와 질감 위치 비교 | 정면 3영상·5장에서 최대값 모델의 Telea 복원 효과가 대조보다 +13.82 pp였다. | 최소 영상 수가 부족했다. 촬영용 렌즈와 표시등의 정체가 독립 확인되지 않았다. 보정한 불확실성 기준도 통과하지 못했다. [보고서와 그림](../../experiments/camera_lens_evidence/README.md) |
| DETR은 어느 방향에 반응했나 | 넓은 ROI에 전달한 가림에서 카메라 사진 4장의 Telea 감소는 화면 왼쪽 +1.20 pp, 중앙 +0.65 pp, 오른쪽 +0.18 pp였다. | 가림의 넓이를 맞췄다. 점수에는 테와 눈 주변 픽셀이 함께 영향을 줄 수 있다. [DETR 실험](../../experiments/glasses_localization/README.md#부위-검증의-현재-결론) |
| 중앙 입력을 연결부와 테 및 안경 렌즈로 나눔 | 정면 표본에서 연결부가 보이는 곳의 효과는 가림 방식에 따라 부호가 달랐다. | 같은 면적의 질감 위치와 비교했다. 물리적인 연결부를 중요 부품으로 확정할 근거가 부족했다. [정면 집계](../../experiments/central_visual_cues/README.md) |

슬라이드에는 **정면에서 눈 사이와 일부 외측의 픽셀에 민감했지만 모델과 자세에 따라 달랐다**고 적는다.
촬영용 렌즈 자체가 분류의 근거라는 결론에는 위치 정답과 실물에서 가리는 대조가 더 필요하다.

[렌즈 후보 가림 그림](../../experiments/camera_lens_evidence/results/source-removal.svg) · [정면 중앙 부위 그림](../../experiments/central_visual_cues/results/frontal-region-effects.svg) · [DETR 넓은 입력의 가림 그림](../../experiments/glasses_localization/results/own_regions/zoom2/detr-local-regions.svg)
