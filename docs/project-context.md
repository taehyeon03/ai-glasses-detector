# 카메라 안경 분류 프로젝트 진행 보고서

기준일은 2026년 11월 28일(한국 시간)이다.
이 문서는 사용자가 맥락 정리를 요청할 때 갱신한다.

## 목표와 현재 위치

일반 안경과 카메라가 달린 안경을 이미지에서 구분한다. 최종 장치는 Jetson Nano 4GB다. 결과는 감독관에게 `카메라 안경 의심`으로 표시한다. 초기 설계는 안경 영역 검출 후 MobileCLIP-S0로 분류하는 흐름이다. YOLOE-26n은 영역 검출 후보로 확보했다.

노트북에서 데이터 준비와 GPU 입력 경로를 검증했다. MobileCLIP-S0의 로컬 학습은 가중치와 공식 구현의 의존성을 준비하는 단계에 있다.

```mermaid
flowchart TD
    D["데이터 10,000장 검증 완료"]
    G["RTX 4070 입력 변환 검증 완료"]
    W["MobileCLIP 가중치·실행 환경 준비 중"]
    D --> S["MobileCLIP 한 배치 학습"]
    G --> S
    W --> S
    S --> E["검증 성능과 오분류 확인"]
    E --> J["Jetson Nano에서 배포 검증"]
```

## 노트북에서 확인한 결과

| 항목 | 확인 결과 |
|---|---|
| 데이터셋 | Parquet 41개, 이미지 10,000장이다. 릴리스의 SHA-256 검증 항목 47개가 모두 일치했다. |
| 데이터 분할 | 학습 7,000장, 검증 1,500장, 테스트 1,500장이다. 각 분할에서 두 클래스 수가 같다. 인물 그룹, 재생성 계열, 원본 참조 해시, 동일 이미지 해시의 분할 간 중복은 각각 0이다. |
| YOLOE-26n | `yoloe-26n-seg.pt`의 체크섬을 확인했다. 안경 영역 검출 성능은 별도 평가가 필요하다. |
| NumPy와 GPU 입력 | 기존 `iob`에서는 PyTorch 2.2.2와 NumPy 2.2.5를 함께 사용할 때 `torch.from_numpy()`가 실패했다. 프로젝트용 `glasses-gpu`에 NumPy 1.26.4를 적용해 배열 변환과 RTX 4070 전송이 성공했다. |
| 학습 경로 점검 | 실제 학습 이미지 2장으로 OpenCV 전처리, MobileNetV3 순전파, 역전파, 가중치 업데이트를 확인했다. |

로컬 자산은 `C:\workspace\ai-glasses-assets`에 있다. 데이터셋은 `datasets\camera-glasses-research-20261127`, 추출 이미지는 `cache\decoded`, 모델 가중치는 `models` 아래에 있다. 입력 변환을 검증한 Python은 `envs\glasses-gpu\Scripts\python.exe`다.

데이터셋 revision은 `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`다. 현재 분할에서는 같은 제품이 학습과 평가에 등장한다. 처음 보는 제품의 성능과 실제 착용 환경의 성능은 별도 평가가 필요하다. [데이터셋 릴리스](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127)

## 팀 브랜치에 기록된 결과

팀 실험 문서는 임시 MobileCLIP-S0 모델을 배치 크기 1의 ONNX로 변환했다고 기록한다. PC의 검증 이미지 5장에서 PyTorch와 ONNX의 분류 결과가 일치했다. Jetson Nano 검증은 대기 중이다. [팀 실험 문서 `5d028cb`](https://github.com/taehyeon03/ai-glasses-detector/blob/5d028cb365b9eef9475123a06dc06599677559ac/docs/experiments/presentation-methods-20261127.md)

## 이어서 확인할 사항

1. **MobileCLIP-S0 환경 준비.** 공식 가중치 다운로드를 재시도했으나 작업 터미널에서 Apple과 Hugging Face 도메인을 해석하지 못했다. 팀 설정이 고정한 공식 소스는 PyTorch 2.8 이상과 torchvision 0.23 이상을 요구한다. 입력 변환을 검증한 환경의 PyTorch는 2.2.2다. 공식 가중치를 확보한 뒤 요구 버전에 맞는 CUDA 환경을 마련하고 모델을 불러와야 한다. [공식 가중치 경로](https://github.com/apple-aiml-research/ml-mobileclip/blob/48faa0fea4b08d74188b3841771aca6ff2c92852/get_pretrained_models.sh) · [공식 의존성](https://github.com/apple-aiml-research/ml-mobileclip/blob/48faa0fea4b08d74188b3841771aca6ff2c92852/requirements.txt)
2. **MobileCLIP 한 배치 검증.** 실제 학습 이미지에서 손실을 계산하고 가중치가 갱신되는지 확인한다. 이후 팀의 분할을 유지하고, 일반 안경 오탐률과 카메라 안경 재현율을 함께 기록한다. [실험 규약](experiment-protocol.md)
3. **Jetson Nano 실측.** 대상 보드에서 TensorRT 엔진을 만들고 카메라 입력부터 결과까지의 지연과 메모리를 측정한다.

## 소스트리에서 찾기

`setup/yoloe-mobileclip-assets`는 노트북에서 자산과 실행 환경을 준비하는 브랜치다. 앞선 커밋 `3f48a72`에 다운로드 및 체크섬 검증 코드가 있다. `origin`은 개인 저장소이고 `upstream`은 팀 저장소다.
