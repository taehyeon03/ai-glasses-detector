# 실험 목록

각 폴더의 README는 해당 실험의 목적을 설명합니다.
`results/`에는 공개할 수 있는 수치를 보관합니다.

| 폴더 | 확인하려는 질문 | 설정 |
| --- | --- | --- |
| [model_comparison](model_comparison/README.md) | 같은 영상과 경보 기준에서 어떤 모델이 재현율과 오경보를 함께 개선하는가? | [비교 결과와 후속 학습 기준](model_comparison/README.md) |
| [efficient_part_evaluation](efficient_part_evaluation/README.md) | Nano에서 부품 단서를 사용하는 비용을 줄일 수 있는가? | [YOLO와 증류, 조건부 호출 결과](efficient_part_evaluation/README.md) |
| [seedance_part_evaluation](seedance_part_evaluation/README.md) | L1을 붙이면 같은 Seedance 영상에서 카메라 안경을 더 많이 찾는가? | [모델별 결과](seedance_part_evaluation/results/results.md) |
| [video_quality_evaluation](video_quality_evaluation/README.md) | 안경이 Nano 화면에서 작게 잡히면 영상 판정이 어떻게 달라지는가? | [40편 결과](video_quality_evaluation/results/results.md), [PPT 인계](video_quality_evaluation/presentation-handoff.md) |
| [mobilenet_inputs](mobilenet_inputs/README.md) | 사진 전체보다 안경 영역을 보는 것이 유리한가? | [입력 비교](../configs/experiments/input_comparison.json) |
| [global_local_features](global_local_features/README.md) | 전역 특징에 부위 특징을 더하면 개선되는가? | [특징 비교](../configs/experiments/global_local_comparison.json) |
| [video_baselines](video_baselines/README.md) | 기존 모델은 공개 영상에서도 구분하는가? | 실행 명령을 README에 기록 |
| [aspect_ratio](aspect_ratio/README.md) | 영상의 비율을 보존하면 오분류가 줄어드는가? | 실행 명령을 README에 기록 |
| [teacher_student](teacher_student/README.md) | DINOv2의 특징을 경량 학생에게 옮길 수 있는가? | [교사와 학생 비교](../configs/experiments/teacher_student_comparison.json) |
| [dino_input_regions](dino_input_regions/README.md) | DINOv2가 높은 이유를 입력 영역과 가림 검사로 설명할 수 있는가? | [영역 비교](../configs/experiments/dino_input_regions.json) |
| [region_proof_controls](region_proof_controls/README.md) | 부위 위치의 효과를 통제해도 유지되는가? 분류기의 편차를 줄일 수 있는가? | [위치 대조](../configs/experiments/region_proof_controls.json), [추가 실험](../configs/experiments/region_stable_heads.json) |
| [coverage_preserving_inputs](coverage_preserving_inputs/README.md) | 전체 입력을 추가하면 빠진 부품을 보완하는가? 중앙을 제거한 영향은 무엇인가? | [첫 비교](../configs/experiments/coverage_preserving_inputs.json), [후속 대조](../configs/experiments/coverage_preserving_followup.json) |
| [central_visual_cues](central_visual_cues/README.md) | 촬영 각도를 나누어 실제 부위 후보를 가리면 어떤 효과가 나타나는가? | [부위 비교](../configs/experiments/central_visual_cues.json), [입력 특성 비교](../configs/experiments/central_appearance_controls.json) |
| [ema_decisions](ema_decisions/README.md) | 초당 5장의 점수를 2초 동안 EMA로 모으면 판정이 어떻게 달라지는가? | [공유 평가 안내](../docs/guides/shared_video_evaluation.md) |
| [worn_video_evaluation](worn_video_evaluation/README.md) | 제공받은 착용 영상에서 고정한 모델은 카메라 안경을 얼마나 놓치는가? | [영상 목록](../data_manifests/video/provided_wearing_20261201.json) |
| [youtube_frontal_evaluation](youtube_frontal_evaluation/README.md) | 유튜브에서 정면으로 착용한 구간에도 오분류가 남는가? | [정면 평가](../configs/experiments/youtube_frontal_evaluation.json) |
| [camera_lens_evidence](camera_lens_evidence/README.md) | 촬영용 렌즈 후보를 제거하거나 바꿨을 때 점수가 어떻게 달라지는가? | [원본 개입 대조](../configs/experiments/camera_lens_evidence.json) |
| [important_regions](important_regions/README.md) | 같은 면적을 가리면 세 입력의 어느 위치에서 점수가 변하는가? | [위치를 훑는 비교](../configs/experiments/important_regions.json) |
| [glasses_localization](glasses_localization/README.md) | DETR로 안경의 위치와 종류를 예측하면 실제 영상과 부위 검증에서 무엇이 달라지는가? | [학습](../configs/experiments/glasses_detr.json), [가림](../configs/experiments/detr_evidence.json) |
| [feature_importance_validation](feature_importance_validation/README.md) | 허가된 자체 영상에서 중요한 위치와 특징은 표본·분류기에 따라 달라지는가? | [고정 시점 비교](../configs/experiments/fixed_owned_region_importance.json) |
| [product_disjoint_regions](product_disjoint_regions/README.md) | 제품과 인물을 분리해도 특정 부위의 예측력이 더 높은가? | [제품 분리 부위 비교](../configs/experiments/product_disjoint_regions.json) |
| [product_disjoint_appearance](product_disjoint_appearance/README.md) | 색상·흐림·공간 변형의 효과는 점수 이동인가 구별 정보의 손실인가? | [계획과 결과](product_disjoint_appearance/README.md) |

## 결과를 읽는 방법

합성 사진의 테스트와 공개 영상의 평가는 구분합니다.
영상 결과는 개발용이며 정답을 사람이 검수해야 합니다.
모델이 판정을 보류한 구간은 coverage로 별도 보고합니다.
혼동행렬의 행은 실제 클래스입니다.
열은 예측한 클래스입니다.
클래스 순서는 일반 안경과 카메라 안경입니다.

## 기존 실행 ID

`results/` 안의 이름은 당시 실행을 식별하는 값입니다.
체크포인트와 대조하기 위해 기존 이름을 보존합니다.
새 실험은 [양식](template.md)을 복사해서 시작합니다.

| 기존 이름 | 사람이 읽을 이름 |
| --- | --- |
| mobile-evidence | MobileNet의 입력 영역 비교 |
| proposed-evidence | 전역 특징과 부위 특징의 비교 |
| evidence-pilot | 교사와 학생의 비교 |
| imagenet_frozen_mil | CNN을 고정한 부위 분류기 |
| imagenet_aug_mil | 촬영 조건을 증강한 CNN |
| dinov2_frozen_mil | DINOv2를 고정한 부위 분류기 |
| distilled_frozen_mil | 교사 특징을 학습한 학생 |

모델을 불러오는 코드가 사용하는 mode 값도 보존합니다.
과거 실행의 Git commit에서 재현할 때는 당시 경로를 사용합니다.
폴더를 정리하기 전에 끝난 실행을 새 코드에서 이어서 학습하지 않습니다.
새 실행에는 새 기록 폴더를 사용합니다.
