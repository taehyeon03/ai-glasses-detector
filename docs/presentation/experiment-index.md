# 실험마다 무엇을 기준으로 판단했나

[발표 자료 목차](README.md)

| 실험 | 비교에서 고정한 것 | 판단 지표와 원본 |
| --- | --- | --- |
| MobileCLIP 초기 비교 | 검증 이미지 1,500장과 클래스 정의 | 제로샷과 crop 및 1 epoch 파인튜닝의 정확도와 혼동행렬. [기록과 W&B](../project-context.md) |
| 6종 동결 인코더 | 같은 사진과 224 입력. 같은 선형 분류기와 15 epoch. seed 42·43·44 | 검증 F1으로 체크포인트를 선택했다. 테스트 Macro-F1의 평균과 표준편차를 비교했다. [결과](../../experiments/common_classification_baseline/README.md) |
| MobileNet 입력 | 같은 분할과 세 seed | 전체·가림·crop의 합성 test F1과 오탐률. [대조](../../experiments/mobilenet_inputs/README.md) |
| DINO 입력과 풀링 | 같은 동결 인코더 또는 같은 위치. 비교마다 바뀐 요소를 기록 | 전체에서 crop으로 바꾼 효과와 최대값·평균·top-k 차이. [입력](../../experiments/dino_input_regions/README.md), [풀링](../../experiments/dino_pooling/README.md) |
| DETR 확대 | 원본 프레임과 가중치와 EMA 규칙 | 전체 화면과 좁은 crop 및 넓은 crop의 7구간 F1. [DETR](../../experiments/glasses_localization/README.md) |
| 부위 가림 | 같은 이미지와 crop 좌표. 면적이나 질감을 맞춘 가림 | 클래스 확률 또는 margin 변화와 신뢰구간. [렌즈 후보](../../experiments/camera_lens_evidence/README.md), [정면 부위](../../experiments/central_visual_cues/README.md), [허가 영상에 대한 검증](../../experiments/feature_importance_validation/README.md) |
| 제품·인물 간 분리 | 제품과 인물이 겹치지 않도록 probe의 분할을 구성 | 부위별 예측력과 외형 조작에 따른 성능 및 점수 이동. [부위 probe](../../experiments/product_disjoint_regions/README.md), [색과 블러의 영향](../../experiments/product_disjoint_appearance/README.md) |
| 경량 학생과 증류 | 같은 이미지 분할. 비교마다 교사와 학생 입력을 기록 | 학습 비용과 검증 F1 및 독립 테스트를 비교했다. [교사·학생](../../experiments/teacher_student/README.md) |
| 증강과 검출 경로 | 사용한 분할 및 평가 임계값 | crop 흔들림과 motion blur를 바꾼 뒤 실촬영 재현율과 오탐률을 비교했다. [얼굴 기준 crop](../../experiments/detector_motion_augmentation/README.md), [YOLOE crop](../../experiments/yoloe_crop_motion_augmentation/README.md), [공통 집계](../../experiments/model_comparison_plan/evaluation_standard.md) |
| EMA와 투표 | 같은 프레임 점수와 시간 창 | 오경보와 보류 및 경고 도달 시각. [배포에 사용한 비교](../../experiments/decision_rules/README.md), [교란 대조](../../experiments/temporal_decisions/README.md) |
| τ | 검증 자료가 정한 모델별 임계값 | 서로 다른 세션에서 오탐률과 재현율이 함께 어떻게 변하는지 비교했다. [교차표](../../experiments/model_comparison_plan/results/nv-threshold-20261204/threshold-domains.md) |
| 40편 동일 입력 | 영상마다 같은 10장과 고정한 가중치와 임계값 | 영상 F1과 두 클래스 오류 및 보류. [결과](../../experiments/video_quality_evaluation/results/results.md) |
| Nano 경량화 | 동일 프레임의 원본과 압축 가중치 | 모델 크기와 판정 일치 및 파이프라인 지연. [측정](../../experiments/jetson_model_compression/README.md) |

[전체 실험 목록](../../experiments/README.md) · [모델 파일과 실행 지점](../../models/README.md) · [실험 기록 기준](../guides/experiment_protocol.md)
