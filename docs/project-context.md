# 카메라 안경 분류 프로젝트 진행 보고서

기준일은 2026년 11월 28일(한국 시간)이다.
이 문서는 사용자가 맥락 정리를 요청할 때 갱신한다.

## 목표와 현재 위치

일반 안경과 카메라가 내장된 안경을 이미지에서 구분한다. 최종 장치는 Jetson Nano 4GB다. 결과는 감독관에게 `카메라 안경 의심`으로 표시한다. YOLOE-26n으로 안경 영역을 찾고 MobileCLIP-S0로 분류하는 구성을 검토하고 있다.

데이터와 노트북 GPU 환경 준비를 마쳤다. 전체 착용 사진을 입력한 MobileCLIP-S0 제로샷 평가를 끝냈고 W&B 온라인 기록을 확인했다. 로컬 파인튜닝과 Jetson Nano 실측은 대기 중이다.

```mermaid
flowchart TD
    D["데이터와 GPU 환경 준비"] --> E["전체 사진 제로샷 평가 완료"]
    E --> W["W&B 전송 확인"]
    E --> S["판정 점수 분석 완료"]
    S --> R["안경 영역 입력 비교 예정"]
    R --> F["파인튜닝 예정"]
    F --> J["Jetson Nano 실측 예정"]
```

## 노트북에서 확인한 결과

| 항목 | 확인 결과 |
|---|---|
| 데이터셋 | Parquet 41개, 이미지 10,000장이다. 릴리스의 SHA-256 검증 항목 47개가 모두 일치했다. |
| 데이터 분할 | 학습 7,000장, 검증 1,500장, 테스트 1,500장이다. 각 분할에서 두 클래스 수가 같다. 샘플 ID, 인물 그룹, 재생성 계열, 원본 참조 해시, 동일 이미지 해시의 분할 간 중복은 각각 0이다. |
| YOLOE-26n | `yoloe-26n-seg.pt`의 체크섬을 확인했다. 안경 영역 검출 성능은 별도 평가가 필요하다. |
| NumPy와 GPU 입력 | 기존 `iob`에서는 PyTorch 2.2.2와 NumPy 2.2.5를 함께 사용할 때 `torch.from_numpy()`가 실패했다. 프로젝트용 `glasses-gpu`에 NumPy 1.26.4를 적용해 배열 변환과 RTX 4070 전송이 성공했다. |
| 학습 경로 점검 | 학습 이미지 2장으로 OpenCV 전처리, MobileNetV3 순전파, 역전파, 가중치 업데이트를 확인했다. |
| MobileCLIP-S0 | 공식 구현과 검증된 가중치를 설치했다. `mobileclip-cu128`의 PyTorch 2.8.0+cu128과 torchvision 0.23.0+cu128 조합으로 RTX 4070 Laptop GPU에서 평가를 완료했다. |

로컬 자산은 `C:\workspace\ai-glasses-assets`에 있다. 데이터셋은 `datasets\camera-glasses-research-20261127`, 추출 이미지는 `cache\decoded`, 모델 가중치는 `models` 아래에 있다. MobileCLIP 평가에 사용한 Python은 `envs\mobileclip-cu128\Scripts\python.exe`다. [고정한 MobileCLIP 소스](https://github.com/apple-aiml-research/ml-mobileclip/tree/48faa0fea4b08d74188b3841771aca6ff2c92852)

데이터셋 revision은 `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`다. 현재 분할에서는 같은 제품이 학습과 평가에 등장한다. 처음 보는 제품의 성능과 실제 착용 환경의 성능은 별도 평가가 필요하다. [데이터셋 릴리스](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127)

## 전체 사진 제로샷 기준 성능

파인튜닝 전 MobileCLIP-S0에 전체 착용 사진을 입력하고, 일반 안경과 카메라 안경을 설명하는 두 영문 문장과의 유사도를 비교했다. 카메라 안경 점수 0.50을 판정 기준으로 사용했다. 검증 이미지 1,500장의 개별 예측에서 혼동 행렬을 다시 집계해 실행 기록과 일치함을 확인했다.

| 실제 ↓ / 모델 예측 → | 일반 안경 | 카메라 안경 | 합계 |
| --- | ---: | ---: | ---: |
| 일반 안경 | 746 | 4 | 750 |
| 카메라 안경 | 685 | 65 | 750 |

전체 정확도는 **54.07%**, macro-F1은 **0.421**, 카메라 안경 재현율은 **8.67%**, 일반 안경 오탐률은 **0.53%**였다. 판정 기준을 결정하기 전 점수 순위의 ROC-AUC는 **0.756**이었다.

| 검증 세트에서 비교한 기준 | 일반 안경 오탐 | 카메라 안경 탐지 |
| --- | ---: | ---: |
| 고정 기준 0.50 | 4/750장 · 0.53% | 65/750장 · 8.67% |
| 오탐률 1% 이하 | 7/750장 · 0.93% | 72/750장 · 9.60% |
| 오탐률 5% 이하 | 36/750장 · 4.80% | 146/750장 · 19.47% |
| 오탐률 10% 이하 | 74/750장 · 9.87% | 274/750장 · 36.53% |

대안 기준은 이 검증 세트에서 오탐 상한을 지키면서 탐지율이 가장 높은 점을 찾은 결과다. 오탐률을 5%까지 허용해도 카메라 안경 604장을 놓쳤다. 다음 비교에서는 같은 오탐 상한에서 탐지율이 개선되는지 본다. 최종 테스트는 모델과 판정 기준을 정한 뒤 한 번 실시한다.

## W&B와 재현 기록

11월 28일 15시 38분에 `abscbn11112-chosun-university/camera-glasses` 프로젝트로 검증 결과를 전송했다. 실행 ID는 `3lopr6q7`이다. 노트북 로그에서 전송 완료와 오류 0건을 확인했다. 이 실행에는 배치별 처리 건수, 누적 혼동 행렬 수치, 최종 지표가 있다. [W&B 실행 기록](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/3lopr6q7)

대표 실행의 로컬 경로는 `C:\workspace\ai-glasses-assets\runs\mobileclip-zero-shot-20261128T063715144918Z`다. `summary.json`에는 성능 지표, `validation-predictions.jsonl`에는 개별 예측, `provenance.json`에는 실행 조건과 소스 커밋 `3f13d17`이 들어 있다. `validation-score-diagnostics.png`에는 저장된 예측에서 계산한 점수 분포와 오탐·탐지 관계를 담았다.

점수 분포 그래프, ROC-AUC, 오탐 상한별 표를 다음 W&B 실행에 기록하도록 커밋 `0c40602`에서 추가했다. 새 항목의 저장은 오프라인으로 검증했고 온라인 기록은 다음 실행에서 확인한다. 원본 이미지, 개별 예측 파일, 가중치는 로컬에 보관한다.

## 팀 브랜치에 기록된 결과

팀 실험 문서는 임시 MobileCLIP-S0 모델을 배치 크기 1의 ONNX로 변환했다고 기록한다. PC의 검증 이미지 5장에서 PyTorch와 ONNX의 분류 결과가 일치했다. Jetson Nano 검증은 대기 중이다. [팀 실험 문서 `5d028cb`](https://github.com/taehyeon03/ai-glasses-detector/blob/5d028cb365b9eef9475123a06dc06599677559ac/docs/experiments/presentation-methods-20261127.md)

## 이어서 확인할 사항

1. **안경 영역이 주는 효과.** YOLOE-26n으로 안경 영역을 추출할 수 있는지 확인한다. 전체 사진과 잘라낸 사진을 같은 검증 세트와 같은 MobileCLIP 설정으로 평가한다. 영역 검출 실패 건수와 오탐 상한 1%, 5%, 10%에서의 탐지율을 기록한다.
2. **MobileCLIP 파인튜닝.** 학습 이미지 한 배치에서 손실, 역전파, 가중치 갱신까지 확인한 뒤 학습 이미지 7,000장으로 학습한다. 검증 세트에서 기준 성능과 혼동 행렬을 비교하고, 처음 보는 제품과 실제 착용 환경은 별도 평가로 다룬다. [실험 규약](experiment-protocol.md)
3. **Jetson Nano 실측.** 보드에서 카메라 입력부터 판정까지의 지연 p50/p95, FPS, 최대 메모리, 온도를 기록한다. 노트북 RTX 4070의 GPU 메모리와 Nano의 CPU·GPU 공유 RAM은 장치별로 기록한다. 프로젝트 문서의 초기 목표는 p95 200 ms 이하, 15 FPS 이상, RAM 최대 3.5 GB 이하, 30분 연속 동작이다. Jetson 수치는 실측 대기 중이다. [성능 요구사항](requirements.md)

## 소스트리에서 찾기

- `setup/yoloe-mobileclip-assets`의 `3f48a72`에 다운로드와 체크섬 검증, `2218d38`에 MobileCLIP 설치와 GPU 점검 코드가 있다.
- `eval/mobileclip-zeroshot`의 작업 폴더는 `C:\workspace\ai-glasses-zero-shot`이다. `aeb9a55`는 제로샷 평가, `3f13d17`은 W&B와 실시간 기록, `0c40602`는 판정 점수 분석이다.
- `origin`은 개인 저장소이고 `upstream`은 팀 저장소다.
