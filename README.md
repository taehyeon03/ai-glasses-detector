# 카메라 안경 탐지 (ai-glasses-detector)

일반 안경과 카메라가 달린 안경을 구분하고, 카메라가 있다고 판단하면 **카메라 안경 의심**을 알립니다.
최종 실행 장치는 Jetson Nano 4GB입니다. 판정은 감독관 보조용입니다.

## 학습과 평가에 쓰인 자료

- [Hugging Face 학습 이미지 10,000장](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127)
- [직접 촬영한 평가 영상 10편 (Google Drive)](https://drive.google.com/drive/folders/1Plj9lPceN05GQtlEDTI7om83HBwg1v-E) · 일반 안경 7편과 카메라 안경 3편
- [Seedance 평가 영상 40편 (Google Drive)](https://drive.google.com/drive/folders/1q3ZXEfJEQK9D4wWr_JgepBigA4ovgnru) · 일반 안경과 카메라 안경이 각 20편

평가 영상은 로그인 없이 볼 수 있습니다. [사용한 자료와 재현 방법](docs/guides/data_access.md)에서 파일 목록과 Nano 프레임 안내를 확인할 수 있습니다.

[가중치 ZIP](https://drive.google.com/file/d/1XkIcNKHNpzTVtjQfkEV2dsDVcjrEgtll/view?usp=drivesdk) · [모델별 가중치와 실행 안내](docs/guides/model_handoff.md)

## 대표 모델

자세한 내용은 [models/](models/README.md)에 있습니다.

| 모델 | 만든 사람 | 대표 성능 |
| --- | --- | --- |
| [YOLOE + MobileCLIP (블러 증강, 2단계 경고)](models/daepil_yoloe_mobileclip/README.md) | 대필이 | 실촬영 11영상 2단계 경고 F1 100% |
| [YuNet 부위 + DINOv2 고정 특징](models/taehyeon_dinov2_regions/README.md) | 태현 | 과거 YouTube 개발 평가 72구간 F1 91.11% |
| [DETR ResNet-50 + 2배 확대 입력](models/taehyeon_detr_glasses/README.md) | 태현 | 자체 정면 7구간 F1 100% |

## 폴더 구조

```text
models/            대표 모델 3개의 설명 (선택 이유, 성능, 설정, 가중치 위치)
hw/                Jetson Nano에서 돌리는 코드 (카메라, 실행기, 스피커, 웹 화면)
camera_glasses/    태현 실험의 재사용 코드 (데이터, 모델, 학습, 평가, 추론)
pipeline/          초기 공통 코드와 대필이 2단계 경고 (two_stage_warning.py)
tools/             사람이 직접 실행하는 명령 (카메라 미리보기, 영상 평가, 보고서)
scripts/           단발성 스크립트 (Nano 묶음 변환, MobileCLIP 학습, 경고음 생성 등)
configs/experiments/  실험별 설정 JSON
experiments/       태현의 실험별 설명과 공개 결과 (목록: experiments/README.md)
data_manifests/    평가 영상의 출처와 구간 목록
docs/              안내서, 비교 문서, 연구 근거, 과거 기록
requirements/      용도별 Python 의존성
tests/             단위 테스트
```

## 먼저 볼 문서

- [평가 결과 세 가지](docs/presentation/evaluation.md) · 합성 이미지 test, 직접 촬영 영상, Seedance 영상
- [PPT 발표 근거와 그림](docs/presentation/README.md) · 모델 입력부터 학습 및 테스트와 Nano 실측까지
- [합성 영상 40편으로 비교한 결과](experiments/video_quality_evaluation/results/results.md) · 합성 원본과 Nano 공간 재현
- [기존 영상 비교](experiments/model_comparison/README.md) · 합성 영상 15개와 실촬영 영상 평가
- [두 접근 방식 비교](docs/approach-comparison.md): 대필이 MobileCLIP 방식과 태현 DINOv2 방식
- [모델별 가중치와 실행 안내](docs/guides/model_handoff.md): 가중치 받는 곳, 설치, 같은 입력으로 비교하는 기준
- [Jetson Nano 실행 순서](hw/JETSON.md) · [하드웨어 코드 설명](hw/README.md)
- [실험 목록](experiments/README.md) · [진행 기록](docs/progress-log.md)
- [카메라 시험 안내](docs/guides/camera_testing.md) · [공유 영상 평가](docs/guides/shared_video_evaluation.md)
- [실험 규약](docs/guides/experiment_protocol.md) · [공통 규칙 AGENTS.md](AGENTS.md) · [폴더·이름 기준](docs/guides/repository_structure.md)
- [프로젝트 진행 문서](docs/project-context.md)

## 자주 쓰는 명령

저장소 최상위 폴더에서 실행합니다.

```bash
# 노트북 카메라로 미리보기 (설치: docs/guides/camera_testing.md)
bash tools/preview_camera.sh --geometry-policy letterbox

# 대필이 2단계 경고 재생
python -m scripts.replay_two_stage_warning models/daepil_yoloe_mobileclip/scores.json replay.json

# Nano 묶음 만들기 (PC)
python scripts/make_nano_bundle.py ~/.local/share/ai-glasses-models/pilot-dinov2_frozen_mil-s42 --out nano-dinov2-s42

# 스피커·판정 모의 점검
python3 -m hw.check_speaker --simulate

# 테스트
python -m unittest discover -s tests
```

## 데이터와 가중치

- 학습 자료: [Hugging Face 데이터셋](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127) (학습 7,000 · 검증 1,500 · 테스트 1,500, 같은 제품이 분할 사이에 등장)
- 이미지, 얼굴 데이터, 체크포인트는 Git에 올리지 않습니다. 가중치를 받는 방법과 설치는 [모델별 가중치와 실행 안내](docs/guides/model_handoff.md)에 있습니다.
- 평가 영상은 [사용 허가를 확인한 자료](docs/research/authorized_video_sources.md)만 씁니다.

## 남은 일

- Jetson Nano 4GB에서 YOLO11n을 검증하고 카메라부터 경보까지의 지연을 측정
- 실제 카메라를 30분 연속 구동하고 속도와 메모리의 변화를 기록
- 처음 보는 제품과 독립 촬영분으로 최종 평가
- 여섯 기본 모델의 학습 조건을 맞추고 검증 기준으로 최종 체크포인트 선택
