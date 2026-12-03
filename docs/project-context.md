# 카메라 안경 분류 프로젝트 진행 보고서

기준일은 2026년 11월 28일(한국 시간)이다.
이 문서는 사용자가 맥락 정리를 요청할 때 갱신한다.

## 목표와 현재 위치

일반 안경과 카메라가 내장된 안경을 이미지에서 구분한다. 최종 장치는 Jetson Nano 4GB다. 결과는 감독관에게 `카메라 안경 의심`으로 표시한다. YOLOE-26n으로 안경 영역을 찾고 MobileCLIP-S0로 분류하는 구성을 검토하고 있다.

데이터와 노트북 GPU 환경 준비를 마쳤다. 전체 사진 제로샷, YOLOE 안경 영역 제로샷, 전체 사진 1회 파인튜닝을 동일한 합성 검증 이미지 1,500장으로 비교했다. 검증 정확도는 각각 54.07%, 60.87%, 99.47%였다. 최종 테스트, 처음 보는 제품, 실제 착용 영상과 Jetson Nano 실측은 대기 중이다.

```mermaid
flowchart TD
    D["데이터와 GPU 환경 준비"] --> E["전체 사진 제로샷 평가"]
    E --> R["YOLOE 안경 영역 비교"]
    E --> F["전체 사진 1회 파인튜닝"]
    R --> V["같은 검증 세트로 비교"]
    F --> V
    V --> W["W&B 기록 동기화"]
    V --> J["최종 테스트와 Jetson Nano 실측 대기"]
```

## 노트북에서 확인한 결과

| 항목 | 확인 결과 |
|---|---|
| 데이터셋 | Parquet 41개, 이미지 10,000장이다. 릴리스의 SHA-256 검증 항목 47개가 모두 일치했다. |
| 데이터 분할 | 학습 7,000장, 검증 1,500장, 테스트 1,500장이다. 각 분할에서 두 클래스 수가 같다. 샘플 ID, 인물 그룹, 재생성 계열, 원본 참조 해시, 동일 이미지 해시의 분할 간 중복은 각각 0이다. |
| YOLOE-26n | 가중치 체크섬 확인 후 `eyeglasses` 프롬프트를 사용했다. 검증 사진 1,405/1,500장에서 안경 영역을 검출했다. |
| NumPy와 GPU 입력 | 기존 `iob`에서는 PyTorch 2.2.2와 NumPy 2.2.5를 함께 사용할 때 `torch.from_numpy()`가 실패했다. 프로젝트용 `glasses-gpu`에 NumPy 1.26.4를 적용해 배열 변환과 RTX 4070 전송이 성공했다. |
| 학습 경로 점검 | 학습 이미지 2장으로 OpenCV 전처리, MobileNetV3 순전파, 역전파, 가중치 업데이트를 확인했다. |
| MobileCLIP-S0 | 공식 구현과 검증된 가중치를 설치했다. `mobileclip-cu128`의 PyTorch 2.8.0+cu128과 torchvision 0.23.0+cu128 조합으로 RTX 4070 Laptop GPU에서 평가와 파인튜닝을 완료했다. |

로컬 자산은 `C:\workspace\ai-glasses-assets`에 있다. 데이터셋은 `datasets\camera-glasses-research-20261127`, 추출 이미지는 `cache\decoded`, 모델 가중치는 `models` 아래에 있다. MobileCLIP 평가에 사용한 Python은 `envs\mobileclip-cu128\Scripts\python.exe`다. [고정한 MobileCLIP 소스](https://github.com/apple-aiml-research/ml-mobileclip/tree/48faa0fea4b08d74188b3841771aca6ff2c92852)

데이터셋 revision은 `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`다. 현재 분할에서는 같은 제품이 학습과 평가에 등장한다. 처음 보는 제품의 성능과 실제 착용 환경의 성능은 별도 평가가 필요하다. [데이터셋 릴리스](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127)

## 검증 성능과 혼동 행렬

세 방식 모두 일반 안경 750장과 카메라 안경 750장의 같은 검증 세트를 사용했다. 두 영문 설명과 이미지의 유사도로 카메라 안경 점수를 계산했다. 고정 점수 0.50에서 개별 예측을 다시 집계해 각 실행의 혼동 행렬과 일치함을 확인했다.

| 실험 | 일반 → 일반 | 일반 → 카메라 (오탐) | 카메라 → 일반 (미탐) | 카메라 → 카메라 | 정확도 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전체 사진 제로샷 | 746 | 4 | 685 | 65 | 54.07% |
| YOLOE 안경 영역 제로샷 | 739 | 11 | 576 | 174 | 60.87% |
| 전체 사진 1회 파인튜닝 | 750 | 0 | 8 | 742 | 99.47% |

두 모델을 연결한 실험에서는 YOLOE가 위치를 찾고 MobileCLIP이 잘라낸 사진을 분류했다. YOLOE는 일반 안경 687/750장과 카메라 안경 718/750장에서 상자를 반환했다. 나머지 95장은 전체 사진으로 평가했다. 상자가 나온 동일한 1,405장에서는 ROC-AUC가 전체 사진 0.769에서 안경 영역 0.916으로 올랐다. 상자 위치의 정확도는 정답 좌표와 대조하는 평가가 남아 있다.

파인튜닝은 전체 사진 7,000장을 한 번 처리해 MobileCLIP 이미지 인코더를 갱신했다. 텍스트 인코더를 고정해 같은 설명을 유지했다. 점수 기준 0.50에서 카메라 안경 탐지율은 98.93%였다. YOLOE와 파인튜닝 모델을 연결한 성능은 검증 대기 중이다. 노트북에서 학습과 검증 반복에 112.31초가 걸렸다. PyTorch에서 GPU 메모리 최대 할당은 2,449.12 MiB, 최대 예약은 2,966 MiB였다.

[팀 공유용 시각 요약](experiments/results/mobileclip-20261128/team-brief.png) · [검증 집계 JSON](experiments/results/mobileclip-20261128/validation-summary.json)

| 실험 | ROC-AUC | 검증 오탐률 5% 이하에서 일반 안경 오탐 | 같은 기준에서 카메라 안경 탐지 |
| --- | ---: | ---: | ---: |
| 전체 사진 제로샷 | 0.756 | 36/750장 · 4.80% | 146/750장 · 19.47% |
| YOLOE 안경 영역 제로샷 | 0.903 | 37/750장 · 4.93% | 338/750장 · 45.07% |
| 전체 사진 1회 파인튜닝 | 0.99989 | 22/750장 · 2.93% | 750/750장 · 100.00% |

오탐률 상한 비교는 같은 검증 세트에서 탐지율이 가장 높은 기준을 고른 결과다. 최종 테스트는 모델과 판정 기준을 정한 뒤 한 번 실시한다.

## W&B와 재현 기록

W&B 프로젝트는 `abscbn11112-chosun-university/camera-glasses`다. 첫 제로샷 실행은 15시 38분 온라인 전송을 확인했다. 안경 영역 비교와 파인튜닝은 16시 33분에 노트북의 동기화 완료 표시를 확인했다. 두 최신 실행에 `validation/confusion_matrix` 표와 판정 점수 분석이 들어 있다. 팀원별 W&B 열람 권한은 확인 대기 중이다.

| 실험 | W&B 실행 |
| --- | --- |
| 전체 사진 제로샷 | [3lopr6q7](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/3lopr6q7) |
| YOLOE 안경 영역 제로샷 | [b5uk3xew](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/b5uk3xew) |
| 전체 사진 1회 파인튜닝 | [u485mz6m](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/u485mz6m) |

대표 실행의 로컬 경로는 `C:\workspace\ai-glasses-assets\runs\mobileclip-zero-shot-20261128T063715144918Z`다. `summary.json`에는 성능 지표, `validation-predictions.jsonl`에는 개별 예측, `provenance.json`에는 실행 조건과 소스 커밋 `3f13d17`이 들어 있다. `validation-score-diagnostics.png`에는 저장된 예측에서 계산한 점수 분포와 오탐·탐지 관계를 담았다.

안경 영역 비교의 로컬 실행은 `mobileclip-zero-shot-roi-20261128T072210313312Z`, 파인튜닝은 `mobileclip-finetune-pilot-20261128T072313471420Z`다. 두 실행은 같은 `runs` 폴더에 있다. 원본 이미지, 개별 예측 파일과 가중치는 로컬에 보관한다.

## 팀 브랜치에 기록된 결과

팀 실험 문서는 임시 MobileCLIP-S0 모델을 배치 크기 1의 ONNX로 변환했다고 기록한다. PC의 검증 이미지 5장에서 PyTorch와 ONNX의 분류 결과가 일치했다. Jetson Nano 검증은 대기 중이다. [팀 실험 문서 `5d028cb`](https://github.com/taehyeon03/ai-glasses-detector/blob/5d028cb365b9eef9475123a06dc06599677559ac/docs/experiments/presentation-methods-20261127.md)

## 이어서 확인할 사항

1. **미확인 입력과 최종 테스트.** 모델과 판정 기준을 검증 세트에서 확정한 뒤, 보관한 테스트 이미지 1,500장으로 최종 평가한다. 처음 보는 제품과 실제 착용 영상의 일반 안경 오탐률 및 카메라 안경 탐지율을 별도로 측정한다. [실험 규약](guides/experiment_protocol.md)
2. **Jetson Nano 실측.** 보드에서 카메라 입력부터 판정까지의 지연 p50/p95, FPS, 최대 메모리, 온도를 기록한다. 노트북 RTX 4070의 GPU 메모리와 Nano의 CPU·GPU 공유 RAM은 장치별로 기록한다. 프로젝트 문서의 초기 목표는 p95 200 ms 이하, 15 FPS 이상, RAM 최대 3.5 GB 이하, 30분 연속 동작이다. [성능 요구사항](archive/initial_requirements.md)

## 소스트리에서 찾기

- `setup/yoloe-mobileclip-assets`의 `3f48a72`에 다운로드와 체크섬 검증, `2218d38`에 MobileCLIP 설치와 GPU 점검 코드가 있다.
- `eval/mobileclip-zeroshot`의 작업 폴더는 `C:\workspace\ai-glasses-zero-shot`이다. `aeb9a55`는 제로샷 평가, `3f13d17`은 W&B와 실시간 기록, `0c40602`는 판정 점수 분석이다.
- `eval/yoloe-mobileclip-crops`의 `3e454ae`에 안경 영역 비교 결과가 있다.
- `train/mobileclip-s0-pilot`의 `bb438bf`에 파인튜닝 검증 결과가 있다.
- `origin`은 개인 저장소이고 `upstream`은 팀 저장소다.
- `share/mobileclip-results-20261128`에서 팀 `main`과 이번 평가·학습·환경 준비 브랜치를 한 번에 볼 수 있다. [팀 GitHub 저장소](https://github.com/taehyeon03/ai-glasses-detector)
