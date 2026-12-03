# 카메라 안경 구분 실험

일반 안경과 카메라가 있는 안경을 구분합니다.
최종 실행 장치는 Jetson Nano 4GB입니다.
카메라가 있다고 판단한 경우에는 **카메라 안경 의심**을 출력합니다.

## 지금까지 한 일

- **대필(daepil)**: YOLOE로 안경을 찾고 MobileCLIP으로 분류하는 방식을 실험했습니다. 자르기·모션 블러 증강을 비교하고, 서로 다른 프레임으로 의심과 경고를 확인하는 2단계 판정 코드와 재생 결과를 공유했습니다. [모델과 동작 설명](docs/experiments/model-runtime.md)
- **태현(taehyeon03)**: MobileNet·DINOv2와 안경 위치 탐지 방식을 비교하고, 실제 착용 영상에서 오류를 분석했습니다. 부위 가림과 색상·흐림·공간 변형을 시험했으며, 제품과 인물을 분리한 105개 학습으로 중요한 단서를 검증했습니다. [부위 비교](experiments/product_disjoint_regions/README.md) · [특징 비교](experiments/product_disjoint_appearance/README.md)

현재 특정 부위·특징이 가장 중요하다는 결론은 미확정입니다.
독립적인 실제 제품 평가와 Jetson Nano의 속도·메모리 실측이 남아 있습니다.

## 모델별 실행과 가중치

| 담당 | 실행 경로 | 가중치 받는 방법 |
| --- | --- | --- |
| 대필 · YOLOE-26n → MobileCLIP-S0 | PC PyTorch 안경 영역 분류와 2단계 의심·경고 | [최종 체크포인트와 설치 안내](docs/guides/model_handoff.md#대필--yoloe와-mobileclip) |
| 태현 · YuNet → DINOv2 또는 MobileNet | 노트북 카메라와 Jetson Nano용 ONNX 묶음 | [모델별 묶음과 실행 안내](docs/guides/model_handoff.md#태현--yunet과-dinov2mobilenet) |

[같은 입력으로 비교할 때의 기록 기준](docs/guides/model_handoff.md#같은-입력으로-비교할-때)도 확인할 수 있습니다.

## 먼저 볼 문서

- [실험 목록](experiments/README.md)에서 비교 목적과 결과를 확인합니다.
- [카메라 시험 안내](docs/guides/camera_testing.md)에 노트북에서 실행하는 방법이 있습니다.
- [영상 시험 안내](data_manifests/video/README.md)에 유튜브 구간을 평가하는 방법이 있습니다.
- [실험 규약](docs/guides/experiment_protocol.md)은 모든 실험에 적용됩니다.
- [폴더와 이름을 정하는 기준](docs/guides/repository_structure.md)을 따라 새 코드를 추가합니다.

## 2026-12-03 중요 부위·특징 검증

현재 특정 위치나 특징이 가장 중요하다는 결론은 확정하지 못했습니다.
[제품·인물을 분리한 105개 부위 비교](experiments/product_disjoint_regions/README.md)에서는 단일 부위의 우월성 기준을 통과하지 못했습니다.
[입력 특성의 개발·확인 비교](experiments/product_disjoint_appearance/README.md)에서는 공간 변형에 대한 고정 임계값의 민감도를 재현했습니다.
그러나 점수 순위의 구별 능력 저하나 특정 물리적 부품의 우월성을 입증하지는 못했습니다.
불명확한 결과와 제외 및 실패 기록도 공개 수치에 포함합니다.
공유는 사용자의 main 최신화 요청에 따른 것이며 증명 완료나 배포 승인이 아닙니다.
실제 부품 위치 정답과 독립 제품의 확인 평가 및 Jetson Nano 실측은 남아 있습니다.

## 폴더 구조

```text
camera_glasses/        재사용하는 Python 코드
  annotation/         사람이 확인한 위치를 기록하고 검사
  data/               데이터를 읽고 입력 영역을 변환
  evaluation/         부위의 중요도와 영상에서의 판정을 평가
  experiments/        지표와 실행 조건을 기록
  inference/          ONNX 모델로 추론
  models/             전역 특징과 부위 특징을 결합하는 모델
  training/           비교 조건에 따라 모델을 학습
configs/experiments/  실험별 설정
experiments/          실험 설명과 공개할 결과
  mobilenet_inputs/   전체 사진과 안경 영역을 비교
  global_local_features/ 전역 특징과 부위 특징을 비교
  video_baselines/    기존 모델을 공개 영상에서 비교
  aspect_ratio/       영상의 가로세로 비율을 보존하는 효과를 비교
  teacher_student/   DINOv2 교사와 경량 학생을 비교
  template.md         새 실험의 설명을 작성할 양식
requirements/         용도별 Python 의존성
data_manifests/      평가 자료의 출처와 구간 목록
docs/               실행 안내와 연구 근거 및 과거 기록
tools/              사람이 직접 실행하는 명령
tests/              기존 동작을 검증하는 테스트
```

## 다른 사람의 모델로 같은 영상 평가하기

[공유 평가 안내](docs/guides/shared_video_evaluation.md)에 설치와 실행 절차가 있습니다.
모델 없이도 이용 가능한 로컬 원본에서 같은 구간의 프레임을 만들 수 있습니다.
현재 유튜브 목록의 이용 허락은 확인하지 않았습니다.
[영상의 이용 근거](docs/guides/video_source_permissions.md)를 함께 확인합니다.
본인 모델의 점수를 JSONL로 저장하면 공통 EMA 규칙으로 결과를 계산합니다.
초당 5장과 영상 시각상 2초를 사용합니다.
우리 모델의 같은 결과를 재현하려면 모델 묶음을 별도로 전달받아야 합니다.
공유 평가 도구는 main에 포함되어 있습니다.
원래 개발 이력은 experiments/ema-decisions 브랜치에 보존합니다.

## 실행

저장소의 최상위 폴더에서 명령을 실행합니다.
노트북에서 카메라를 열려면 아래 명령을 사용합니다.
기존 실행 환경과 모델 묶음이 설치되어 있어야 합니다.
설치 방법은 [카메라 시험 안내](docs/guides/camera_testing.md)를 따릅니다.

```bash
bash tools/preview_camera.sh --geometry-policy letterbox
bash tools/review_videos.sh
```

- [팀 공유용 요약](docs/experiments/results/mobileclip-20261128/team-brief.png)에서 작업 과정, 세 실험의 혼동 행렬, Git 브랜치 그래프를 볼 수 있다.
- [두 접근 방식의 비교](docs/approach-comparison.md)에 MobileCLIP 방식과 DINOv2 부위 방식의 합성·영상 성능을 정리했다.
- [프로젝트 진행 문서](docs/project-context.md)에 혼동 행렬과 검증 조건을 정리했다. [집계 JSON](docs/experiments/results/mobileclip-20261128/validation-summary.json)에서 수치를 확인할 수 있다.
- 실행 절차는 [전체 사진 기준 평가](docs/experiments/mobileclip-zero-shot.md), [YOLOE 영역 비교](docs/experiments/yoloe-mobileclip-crops.md), [MobileCLIP 파인튜닝](docs/experiments/mobileclip-finetune-pilot.md)에 있다.

PC에서 교사와 학생을 비교하려면 다음 명령을 사용합니다.
설정에 있는 데이터와 교사 모델의 비공개 경로를 먼저 확인합니다.

```bash
python -m pip install -r requirements/teacher_student.txt
python -m camera_glasses.training.teacher_student \
  --config configs/experiments/teacher_student_comparison.json \
  --runs /mnt/data/camera-glasses-runs/teacher-student-new-run
python -m tools.experiments.validate_run /path/to/completed/run
```

각 실행은 새 폴더에 기록합니다.
학습 환경은 Nano에 설치하지 않습니다.

[AGENTS.md](AGENTS.md)는 모든 실험에 적용된다.
[실험 규약](docs/experiment-protocol.md)은 공통 로그 형식을 설명한다.
공통 파이프라인은 `python -m pipeline.probe --config CONFIG.json --run runs/UNIQUE_ID`로 실행한다.
환경은 `requirements-research.txt`를 참고해서 PC에 마련한다.
실험 설정과 해석은 각 실험 브랜치에 기록한다.
이미지와 체크포인트는 Git에 포함하지 않는다.
실제 Jetson Nano 4GB에서의 검증은 아직 필요하다.
카메라 안경 실물 없이 공개 영상으로 시험하는 방법은 [YouTube 테스트 세트](youtube_test/README.md)에 있다.
Nano에서 실행할 하드웨어 코드는 [hw/](hw/README.md)에 있다.
경고 스피커와 연속 프레임 판정은 `python3 -m hw.check_speaker --simulate`로 점검한다.

## 현재 확인한 범위

학습 자료는 [Hugging Face 데이터셋](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127)입니다.
학습에는 7,000장을 사용합니다.
검증과 테스트에는 각각 1,500장을 사용합니다.
이 분할에는 같은 제품이 함께 등장합니다.

공개 영상에서 확인한 결과는 개발용 비교입니다.
영상의 정답은 사람이 검수를 완료한 상태가 아닙니다.
DINOv2의 입력 영역을 비교한 추가 실험을 완료했습니다.
사진 전체의 영상 F1은 평균 49.85%였습니다.
안경 전체는 70.70%였고 세 부위는 78.44%였습니다.
세 부위 조건의 seed별 점수는 91.11%와 76.16% 및 68.05%였습니다.
평균은 seed 3개에서 계산했습니다.
이 비교에는 공통으로 판정한 이진 구간 72개를 사용했습니다.
자세한 해석은 [입력 영역을 비교한 실험](experiments/dino_input_regions/README.md)에 있습니다.

추가로 같은 크기의 세 crop을 사용한 대조 실험을 완료했습니다.
기존 분류기의 영상 F1은 다섯 seed에서 평균 82.95%였습니다.
평균 특징의 선형 분류기는 89.43%였습니다.
관측한 표준편차는 10.37 pp에서 0.62 pp로 줄었습니다.
평균 성능 차이의 95% 구간에는 0이 포함됩니다.
따라서 평균 성능의 우월성은 아직 확정하지 않습니다.
사용자가 표시한 38장의 위치를 이용한 가림 실험도 완료했습니다.
촬영용 렌즈를 식별했다는 결론은 아직 내리지 않습니다.
자세한 수치와 한계는 [부위 선택과 분류기를 검증한 실험](experiments/region_proof_controls/README.md)에 있습니다.

관측 범위를 넓힌 후속 실험도 완료했습니다.
전체 입력과 양쪽 세부 입력을 함께 쓴 조건은 F1이 75.90%였습니다.
기존 세 부위의 89.43%보다 낮았습니다.
기존 세 부위를 모두 유지하면서 전체를 추가한 조건도 83.94%였습니다.
따라서 이 변경을 개선 모델로 채택하지 않습니다.
중앙만 사용한 조건은 89.55%였지만 기존보다 높다고 확정할 근거는 부족했습니다.
표시한 부품 후보를 지워도 중앙 입력이 같은 사례를 별도로 확인했습니다.
자세한 실패 결과는 [전체 입력을 보존한 실험](experiments/coverage_preserving_inputs/README.md)에 있습니다.

추가로 눈 사이 crop 안의 작은 부위 후보를 가리는 검사를 완료했습니다.
촬영 각도를 나누어 정면에서 실제 부위가 구분되는 사례를 따로 비교했습니다.
연결부와 테 및 광학 렌즈 중 어느 하나가 일관되게 더 중요하다는 근거는 확인하지 못했습니다.
기존 코드의 bridge_only는 기하학적인 crop의 이름이며 실제 연결부의 정답을 뜻하지 않습니다.
자세한 결과는 [중앙 입력의 시각적 단서를 비교한 실험](experiments/central_visual_cues/README.md)에 있습니다.

> 판정은 감독관 보조용이다. 크롤링 이미지·얼굴 데이터는 이 저장소에 올리지 않는다.

## 평가 영상의 사용 근거

새 영상 평가는 [사용 허가를 확인한 자료](docs/research/authorized_video_sources.md)로 제한합니다.
원본의 해시와 허가 근거는 [승인 목록](data_manifests/video/approved_sources_20261202.json)에 기록합니다.
새 실험은 `camera_glasses.data.source_permissions`로 원본이나 파생 프레임의 출처를 확인해야 합니다.
공개 링크나 코드의 라이선스만으로 영상의 사용 허가를 대신하지 않습니다.
허가된 자체 영상의 개발 평가는 수행했습니다.
Jetson Nano 4GB에서의 속도와 메모리도 아직 측정하지 않았습니다.

## 기록을 보존하는 기준

[AGENTS.md](AGENTS.md)에 공통 요구사항이 있습니다.
실험마다 학습과 검증 및 테스트의 loss와 accuracy와 F1을 저장합니다.
혼동행렬도 저장합니다.
이미지와 체크포인트는 Git에 올리지 않습니다.
기존 결과 파일의 실행 ID와 해시 및 당시 경로는 원래 값을 유지합니다.
초기 계획은 [과거 요구사항](docs/archive/initial_requirements.md)에 보존합니다.

## main에 합쳐진 팀 공유 결과

MobileCLIP의 팀 공유 결과는 [당시 README](docs/archive/mobileclip_shared_main_20261201.md)에 보존했습니다.
기존 main의 pipeline과 scripts도 호환성을 위해 보존했습니다.
현재 카메라와 영상 시험은 tools의 안내를 사용합니다.
