# 폴더와 이름을 정하는 기준

## 코드를 놓는 위치

재사용할 함수는 `camera_glasses/`에 둡니다.
사람이 실행하는 명령은 `tools/`에 둡니다.
두 곳 모두 역할에 맞는 하위 폴더를 사용합니다.
저장소의 최상위 폴더에서 `python -m 패키지.모듈`로 실행합니다.
파일을 직접 실행하는 경로보다 모듈 경로를 사용합니다.

설정은 `configs/experiments/`에 둡니다.
대표 모델의 설명은 `models/<만든사람>_<방식>/README.md`에 둡니다.
Jetson Nano 코드는 `hw/`에 둡니다.
실험 설명은 `experiments/<비교_목적>/README.md`에 둡니다.
공개할 결과는 같은 폴더의 `results/`에 둡니다.
데이터의 출처와 구간 목록은 `data_manifests/`에 둡니다.
실제 이미지와 모델은 저장소 밖에 보관합니다.

## 이름을 정하는 방법

브랜치는 `experiments/teacher-student-comparison`처럼 비교 목적을 표현합니다.
공통 코드를 정리하는 브랜치에는 `maintenance/`를 사용할 수 있습니다.
브랜치 이름에 도구의 이름을 넣지 않습니다.
새 파일에는 `pilot`이나 `proposed`처럼 역할이 불명확한 단어를 피합니다.
Python 파일과 폴더에는 소문자와 밑줄을 사용합니다.
브랜치에는 소문자와 하이픈을 사용합니다.

## 기존 경로와의 대응

| 이전 경로 | 현재 경로 |
| --- | --- |
| pipeline/ | camera_glasses/ 안의 역할별 폴더 |
| scripts/ | tools/ 안의 역할별 폴더 |
| docs/experiments/ | experiments/ |
| docs/experiments/results/ | 각 실험의 results/ |
| youtube_test/ | data_manifests/video/ |
| requirements-*.txt | requirements/ 안의 용도별 파일 |
| scripts/run_laptop_camera.sh | tools/preview_camera.sh |
| scripts/run_youtube_test.sh | tools/review_videos.sh |
| pipeline.mobile_train | camera_glasses.training.mobilenet |
| pipeline.proposed_train | camera_glasses.training.global_local |
| pipeline.evidence_pilot_train | camera_glasses.training.teacher_student |
| scripts.compare_youtube_models | tools.evaluation.compare_video_models |
| scripts.validate_run | tools.experiments.validate_run |

모델의 mode와 과거 실행 ID는 기존 체크포인트와 연결됩니다.
이 값들은 바꾸지 않습니다.
저장된 결과 파일은 당시 실행의 기록을 보존합니다.
이전 경로가 들어 있는 로그도 원본 그대로 둡니다.
기존 모델 묶음과 비공개 데이터의 경로도 유지합니다.

## 새 실험을 시작할 때

최신 main에서 목적이 드러나는 브랜치를 만듭니다.
[실험 양식](../../experiments/template.md)을 복사합니다.
[실험 규약](experiment_protocol.md)에 따라 로그를 저장합니다.
실행별로 고유한 결과 폴더를 사용합니다.
공통 코드는 main에서 관리합니다.
