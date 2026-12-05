# 테스트 구성과 모델별 결과

[발표 자료 목차](README.md)

| 자료 | 규모와 단위 | 역할 |
| --- | --- | --- |
| Hugging Face 합성 사진 | 학습 7,000장과 검증 1,500장 및 테스트 1,500장 | 인물 그룹으로 나눴다. 제품은 여러 분할에 걸친다. 검증으로 체크포인트를 고른 뒤 고정한 모델을 test에서 평가했다. |
| 실촬영 N0 | 일반 안경 7편의 3초를 5 fps로 추출한 105프레임 | 일반 안경을 얼마나 잘못 경고하는지 확인했다. |
| 실촬영 P1 | 카메라 안경 4편의 3초를 5 fps로 추출한 60프레임 | 카메라 안경을 얼마나 찾는지 확인했다. 양성은 하나의 제품군에 의존한다. |
| Nano 실촬영 N1 | 일반 안경 998프레임 | 실제 광각 카메라 입력의 오탐을 확인했다. 이 입력 중 100장을 보드 처리 시간 비교에 썼다. |
| Nano 실촬영 NV | 일반 안경의 다른 촬영에서 1,000프레임 | 실환경 임계값을 정할 때 사용했다. 최신 생성 영상의 공간 프로필도 여기서 측정했다. |
| 팀 합성 착용 영상 | 카메라 안경 20편과 일반 안경 20편 | 영상마다 정면에 가까운 첫 2초에서 10장을 고정했다. 원본과 Nano 크기를 맞춘 재현본을 비교했다. |

[공통 영상 기준](../../experiments/model_comparison_plan/evaluation_standard.md) · [승인 목록](../../data_manifests/video/approved_sources_20261202.json) · [40편 설정](../../experiments/video_quality_evaluation/README.md)

### 생성 영상의 제품 구성

팀원 네 명이 제품마다 한 편을 제공했다.
제품명의 공백과 구두점을 정규화해서 공개 학습 목록과 대조했다.
학습 제품으로 지정한 8종은 모두 train에 있었다.
카메라 제품은 Mentra Live 238장, Xiaomi AI Glasses 241장, Oakley Meta Vanguard 223장, Oakley Meta HSTN 251장이다.
일반 제품은 MANOMOS GEORGE TITANIUM 53 C1 62장, BLUE ELEPHANT IKER gold 61장, CARIN AIR 3 R C1 61장, Oakley HSTN SQ OX8208 73장이다.
팀이 OOD로 지정한 Meizu StarV Snap과 Ray-Ban RB5228은 공개 학습 목록에 같은 이름이 없었다.
개별 가중치의 전체 학습 자료와 사전학습 자료까지 대조한 것은 아니다.
OOD 8편은 클래스마다 제품 하나를 네 명이 착용한 조건이다.

[공개 학습 제품 목록](../../data_manifests/video/training_products_20261127.json) · [40편 제품 목록](../../experiments/video_quality_evaluation/clip-manifest.json)

## 모델별 성과

합성 이미지 F1은 테스트 1,500장의 결과다.
P1과 N0 및 N1은 0.5에서 측정한 **프레임** 결과다.
생성 40편은 같은 임계값을 사용하는 7/10 투표의 **영상** 결과다.
보드 FPS는 별도로 측정한 Nano CPU 처리량이다.

| 모델 | 합성 사진 F1 | P1 재현율 / N0 오탐 / N1 오탐 | 40편 원본 F1 | 40편 재현 F1 | Nano FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 대필 YOLOE + MobileCLIP | 미측정 | 55.0% / 0.0% / 0.0% | 0.733 | 0.601 | 0.90 |
| MobileNet | 0.9813 | 45.0% / 0.0% / 0.1% | 0.564 | 0.564 | 13.40 |
| DETR | 0.8344 | 80.0% / 14.3% / 16.0% | 0.710 | 0.716 | 1.08 |
| DINOv2 | 0.9707 | 71.7% / 1.9% / 62.2% | 1.000 | 0.774 | 0.88 |
| YOLO11n | 0.9980 | 80.0% / 0.0% / 0.3% | 0.873 | 0.481 | 2.30 |
| 전체 화면 MobileCLIP | 0.9953 | 18.3% / 0.0% / 0.0% | 0.564 | 0.333 | 미측정 |
| YOLOE + CLIP | 0.9647 | 90.0% / 3.8% / 1.5% | 0.822 | 0.771 | 1.03 |

재현본에서 DINOv2와 YOLOE + CLIP은 각각 31편을 맞혔다.
DINOv2는 카메라 안경 14편을 찾았고 일반 안경 3편을 잘못 경고했다.
YOLOE + CLIP은 카메라 안경 18편을 찾았고 일반 안경 7편을 잘못 경고했다.
팀 지정 OOD 카메라 4편에서 DINOv2는 원본 4편을 맞혔다.
재현본에서는 4편을 모두 놓쳤다.

최신 클립 혼동행렬은 일반 안경과 카메라 안경을 행으로 둔다.
열은 일반 안경과 카메라 안경 및 보류 순서다.
보류는 정확도 분모에 남긴다.
기존 실촬영 공통 표는 점수가 없는 프레임을 음성으로 센다.
프레임 오탐률과 영상 보류 수를 같은 지표로 읽을 수 없다.

[합성 사진과 실촬영 및 보드의 수치 원본](../../experiments/model_comparison_plan/results/common-standard-20261204.json) · [40편과 OOD 표](../../experiments/video_quality_evaluation/results/results.md) · [40편 혼동행렬과 EMA 집계](../../experiments/video_quality_evaluation/results/summary.json)
