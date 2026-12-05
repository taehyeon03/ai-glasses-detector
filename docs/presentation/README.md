# 최종 발표에 쓸 실험 근거

이 폴더는 PPT 담당자가 슬라이드를 만들 때 쓰는 자료다.
중간발표 12쪽은 작은 촬영용 부품을 구별하는 문제를 제시했다.
41쪽은 데이터와 제품 분할을 다뤘다.
47쪽은 모델 비교를 제안했다.
48쪽은 얼굴 전체와 안경 crop을 비교하도록 했다.

| 슬라이드 | 넣을 메시지 | 근거와 그림 |
| --- | --- | --- |
| 1. 문제 정의 | 카메라가 달린 안경을 찾는다. 일반 안경을 잘못 경고하는 비용도 크다. | [프로젝트 배경](../project-context.md) |
| 2. 입력 설계 | 전체 입력과 안경 중심 입력을 모두 비교했다. 미세 특징을 살리기 위해 안경이 차지하는 픽셀을 늘렸다. | [모델별 입력과 선택 이유](models-and-training.md) |
| 3. 테스트 구성 | 합성 이미지 test와 직접 촬영 영상 및 Seedance 영상의 순서로 결과를 표시한다. | [데이터와 평가 단위](evaluation.md) |
| 4. 학습 과정 | 대표 모델의 실제 epoch 로그를 보여준다. 각 모델이 체크포인트를 고른 기준을 표기한다. | [학습 그래프 4개](models-and-training.md#학습-결과) |
| 5. 모델이 보는 곳 | DINOv2와 DETR이 어떻게 어텐션을 배분하는지 예시를 보여준다. | [어텐션 생성 방법과 사진의 위치](attention-and-regions.md) |
| 6. 중요한 부분 | 정면의 눈 사이 영역과 외측 모두에서 조건부 민감도가 관찰됐다. 카메라 렌즈 자체의 사용은 확정되지 않았다. | [같은 면적의 가림 실험](attention-and-regions.md#부위-가림-결과) |
| 7. 영상 판정 | 10장 중 7장으로 일시적인 점수 튐을 걸렀다. | [선택 과정과 대안 비교](decision-and-limitations.md) |
| 8. 최종 비교 | DINOv2는 합성 원본에서 높았다. 안경이 작아진 재현본에서 YOLOE + CLIP과 정확도가 같았다. | [모델별 결과](evaluation.md#3-seedance로-생성한-착용-영상-40편), [PPT용 비교 그림](../../experiments/video_quality_evaluation/results/f1-comparison.png) |
| 9. 실측과 한계 | 2초 판정을 하려면 프레임당 200 ms 예산이 필요하다. 실제 입력의 색과 크기 차이가 남아 있다. | [최신 Nano GPU 비교](nano-gpu-results.md) · [임계값과 한계](decision-and-limitations.md) |
| 부록 | 각 실험이 무엇을 고정했고 어떤 지표로 판단했는지 찾을 수 있다. | [실험별 판단 기준](experiment-index.md) |

[모델 이름과 기존 실험 ID](model-names.md) · [PPT용 영상과 어텐션 그림](media/README.md) · [추가 평가 결과](additional-evaluation.md) · [테스트별 어텐션과 가림 표](region-evidence-table.md) · [발표 흐름](presentation-outline.md) · [논문형 결과 그래프와 모델 구조도](model-figures.md)

## PPT 담당자가 바로 쓸 파일

- [Nano GPU 비교표와 발표 문구](nano-gpu-results.md) · [전체 측정값과 로그](../../experiments/efficient_part_evaluation/results/nano-gpu-matrix/README.md#nano에서-실행한-전체-경로)

- [40편 요약 CSV](../../experiments/video_quality_evaluation/results/metrics.csv)와 [혼동행렬 JSON](../../experiments/video_quality_evaluation/results/summary.json)
- [영상 Macro-F1 벡터 그래프](../../experiments/video_quality_evaluation/results/f1-comparison.svg)
- [렌즈 후보 제거 그림](../../experiments/camera_lens_evidence/results/source-removal.svg)
- [정면 부위를 가린 결과](../../experiments/central_visual_cues/results/frontal-region-effects.svg)
- [DETR 학습 곡선](../../experiments/glasses_localization/results/training/learning-curves.svg)
- [W&B 재현 명령과 프로젝트 설정](../../experiments/video_quality_evaluation/README.md#재현)

표마다 평가 단위를 적는다.
[L1과 OR 및 문턱 조정 비교](camera-part-evaluation.md)를 같은 세 자료 순서로 볼 수 있다.
표본 수는 지표와 함께 적는다.
오탐률이 0이면 분모를 함께 적는다.
시연에서 양성 출력은 `카메라 안경 의심`으로 읽는다.

M4의 실제 카메라 구동을 30분 동안 측정했다. 저장 프레임에서 얻은 기존 수치와 실제 카메라에서 얻은 수치를 표에 함께 표시했다. [M4 측정 표](figures/M4-nano-cpu-measurements.png) · [측정 원본](data/m4-live-nano-30min-20261205.json)
