# 모델 입력과 학습 그래프

[발표 자료 목차](README.md)

## 모델에 무엇을 넣었나

| 모델 | 프레임이 모델에 들어가는 방식 | 선택 근거 |
| --- | --- | --- |
| M0 대필 YOLOE + MobileCLIP-S0 | 640 정사각형에 맞춘 화면에서 YOLOE가 안경을 찾는다. 찾은 박스 주변을 정사각형으로 잘라 256 입력으로 넣는다. 검출이 없으면 화면 전체에서 분류용 입력을 만든다. | 검출로 안경을 크게 보여주고 경량 분류기로 점수를 내는 중간발표 방식이다. 대필의 확인된 가중치를 사용했다. [실행 코드](../../hw/daepil_runtime.py), [모델 카드](../../models/daepil_yoloe_mobileclip/README.md) |
| 안경 영역 MobileNet | YuNet으로 가장 큰 얼굴을 고른다. 얼굴 기준점으로 추정한 안경 주변에서 224×224 입력을 만든다. | 입력 영역을 비교했을 때 합성 test의 seed 평균 F1은 전체 사진 96.51%에서 안경 주변 98.00%로 올랐다. CPU 실측에서도 5 fps 예산에 들어온 후보였다. [입력 대조](../../experiments/mobilenet_inputs/README.md), [코드](../../hw/nano_runtime.py) |
| 넓은 안경 영역 DETR | YuNet의 안경 영역을 중심으로 폭과 높이를 두 배 넓힌다. 종횡비를 보존해 320 입력에 넣고 패딩을 픽셀 마스크로 구분한다. | 기존 실촬영 정면 개발 7구간에서 전체 화면 F1은 85.71%였다. 좁은 crop은 70.83%였다. 넓은 crop은 100%였다. 넓은 조건은 개발 결과를 본 뒤 추가했다. [입력 대조와 범위](../../experiments/glasses_localization/README.md), [코드](../../hw/nano_runtime.py) |
| 세 부위 DINOv2 (최댓값) | YuNet이 안경의 세 국소 영역을 정한다. 각 영역은 112×112다. 국소 패치 점수에서 클래스별 최대값을 사용한다. 유효한 국소가 없다면 224×224 전역 입력을 사용한다. | 작은 단서가 전역 평균에서 희석되는지를 검토했다. 최고 점수 한 곳에 의존하면 반사나 테두리에도 민감할 수 있다. [풀링 비교](../../experiments/dino_pooling/README.md), [실행 설정과 지문](../../experiments/video_quality_evaluation/results/models.json) |
| 전체 화면 YOLO11n | 전체 화면을 640×640에 맞춘다. YuNet이나 별도 crop을 두지 않는다. 최고 점수 anchor의 두 클래스 점수 비율을 낸다. | 하나의 모델로 상자와 종류를 처리하는 비교다. 40편에서는 배포 호환 retry4를 사용했다. [학습 설정](../../configs/experiments/model_comparison_M4.json), [코드](../../hw/comparison_onnx_runtimes.py) |
| 전체 화면 MobileCLIP | 별도 검출기를 사용하지 않는다. 원본의 짧은 변을 256에 맞춘 뒤 중앙에서 256×256을 자른다. | 검출 crop 없이도 분류할 수 있는지 보는 비교다. M0과의 차이에는 입력 외에 학습과 가중치가 섞여 있다. [학습 설정](../../configs/experiments/model_comparison_M5.json), [전처리 코드](../../hw/comparison_onnx_runtimes.py) |
| YOLOE + CLIP ViT-B/32 | YOLOE로 안경 상자를 찾는다. 여유를 둔 정사각형을 224×224에 맞추고 CLIP의 픽셀 정규화를 적용한다. 상자가 없으면 전체 화면 경로를 사용한다. | 대필 방식과 비슷한 검출 경로에서 더 큰 CLIP을 비교했다. 속도와 오탐의 변화도 같이 봤다. [학습 설정](../../configs/experiments/model_comparison_M6.json), [export와 전처리](../../tools/export/clip_comparison_onnx.py) |

입력의 종횡비를 보존한 비교는 [영상 입력 보정](../../experiments/aspect_ratio/README.md)에서 볼 수 있다.
40편에서는 모든 모델이 같은 영상 프레임과 0.5 임계값을 사용했다.
모델에 맞는 전처리와 학습 예산은 달랐다.
전체 이미지를 입력하고 동결한 특징에 같은 선형 분류기를 학습한 실험은 [6종 동일 조건 비교](../../experiments/common_classification_baseline/README.md)에서 따로 확인한다.

## 학습 결과

그래프는 각 학습 실행의 `metrics.jsonl`에서 집계값을 가져와 다시 그렸다.
세로 점선은 당시 선택된 epoch다.
제목의 F1은 선택한 체크포인트의 합성 이미지 test 1,500장 성적이다.
그래프의 곡선은 train과 validation이다.

| 모델 | 실제 로그와 그래프 | 체크포인트를 고른 방법 |
| --- | --- | --- |
| 안경 영역 MobileNet | [그래프](figures/M1-mobile-net-learning.png) · [epoch 기록](data/M1-mobile-net.jsonl) | seed 44의 20 epoch 중 검증 기준으로 7을 선택했다. Test F1은 0.9813이다. |
| 세 부위 DINOv2 (최댓값) | [그래프](figures/M3-dinov2-learning.png) · [epoch 기록](data/M3-dinov2.jsonl) | seed 42의 15 epoch 중 검증 기준으로 7을 선택했다. Test F1은 0.9707이다. |
| 전체 화면 YOLO11n | [그래프](figures/M4-yolo11n-learning.png) · [epoch 기록](data/M4-yolo11n.jsonl) | 30 epoch 중 Ultralytics 검출 fitness가 정한 18을 사용했다. 그래프의 train 지표는 모니터링 표본 1,400장이다. Test F1은 0.9980이다. |
| YOLOE + CLIP ViT-B/32 | [그래프](figures/M6-yoloe-clip-learning.png) · [epoch 기록](data/M6-yoloe-clip.jsonl) | pilot과 crop 흔들림 학습 및 motion blur 학습을 순서대로 진행했다. 정해진 방법에 따라 마지막 단계 3을 사용했다. Test F1은 0.9647이다. |

M6의 각 단계에서는 입력과 train 집계 표본 수가 달라진다.
검증점의 오르내림을 같은 학습 분포에서의 수렴 속도처럼 읽지 않는다.
탐지 loss와 분류 loss는 서로 다른 척도다.
학습 시간이 같은 실험으로 설명하지 않는다.

원본 epoch 로그의 지문은 [학습 출처 목록](data/training-sources.json)에 있다.
이력의 run ID와 선택 기준은 [공통 비교 기록](../../experiments/model_comparison_plan/results/common-standard-20261204.json)에 있다.
그래프를 다시 만들 때는 `python docs/presentation/plot-learning-curves.py`를 실행한다.
