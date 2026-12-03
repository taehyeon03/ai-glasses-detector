# AI Glasses Detector

합성 착용 사진을 바탕으로 **일반 안경과 카메라가 내장된 안경을 구분**하는 임베디드 비전 프로젝트다. 최종 실행 장치는 Jetson Nano 4GB다. 결과는 감독관에게 `카메라 안경 의심`으로 표시한다.

## 이번에 구현한 방식

YOLOE-26n으로 안경 위치를 찾고, 그 영역을 잘라 MobileCLIP-S0로 분류하는 흐름을 구현했다. YOLOE는 검증 사진 1,500장 중 1,405장에서 상자를 반환했다. 상자가 나온 사진에서는 잘라낸 영역을 사용했고, 나머지 95장에서는 전체 사진을 사용했다.

```mermaid
flowchart LR
    A["착용 사진"] --> B{"YOLOE 안경 상자"}
    B -->|상자 있음| C["안경 영역을 자름"]
    B -->|상자 없음| D["전체 사진 사용"]
    C --> E["MobileCLIP 분류"]
    D --> E
```

## 검증 결과

세 실험을 같은 합성 검증 이미지 1,500장으로 비교했다. 일반 안경과 카메라 안경은 각각 750장이다. 아래 정확도와 탐지율은 점수 기준 0.50에서 계산했다.

| 실험 | 정확도 | 카메라 안경 탐지율 | 일반 안경 오탐 | W&B |
| --- | ---: | ---: | ---: | --- |
| 전체 사진 · 학습 전 MobileCLIP | 54.07% | 65/750장 · 8.67% | 4장 | [실행 기록](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/3lopr6q7) |
| YOLOE 안경 영역 · 학습 전 MobileCLIP | 60.87% | 174/750장 · 23.20% | 11장 | [실행 기록](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/b5uk3xew) |
| 전체 사진 · 1회 파인튜닝 MobileCLIP | **99.47%** | **742/750장 · 98.93%** | **0장** | [실행 기록](https://forge.coreweave.com/wandb/abscbn11112-chosun-university/camera-glasses/runs/u485mz6m) |

99.47%는 전체 착용 사진 7,000장으로 이미지 인코더를 학습한 MobileCLIP의 단독 결과다. 학습과 검증에 일부 동일 제품이 등장한다. YOLOE와 파인튜닝 모델을 연결한 평가, 최종 테스트 이미지 1,500장 평가, 새로운 제품과 실제 착용 영상 평가, Jetson Nano 실측은 대기 중이다.

## 재현과 검토

- [팀 공유용 요약](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/experiments/results/mobileclip-20261128/team-brief.png)에서 작업 과정, 세 실험의 혼동 행렬, Git 브랜치 그래프를 볼 수 있다.
- [프로젝트 진행 문서](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/project-context.md)에 혼동 행렬과 검증 조건을 정리했다. [집계 JSON](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/experiments/results/mobileclip-20261128/validation-summary.json)에서 수치를 확인할 수 있다.
- 실행 절차는 [전체 사진 기준 평가](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/experiments/mobileclip-zero-shot.md), [YOLOE 영역 비교](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/experiments/yoloe-mobileclip-crops.md), [MobileCLIP 파인튜닝](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/experiments/mobileclip-finetune-pilot.md)에 있다.

## 데이터와 실험 규약

현재 과업은 카메라가 있는 안경과 일반 안경의 이진 분류다.
데이터는 [Hugging Face](https://huggingface.co/datasets/KTH03/camera-glasses-research-20261127)에 있다.
학습에는 7,000장을 사용한다.
검증에는 1,500장을 사용한다.
최종 테스트에는 1,500장을 사용한다.
제품은 여러 분할에 등장한다.
현재 데이터에는 안경을 쓰지 않은 클래스가 없다.
현재 데이터에는 카메라가 없는 스마트 안경도 없다.

[AGENTS.md](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/AGENTS.md)는 모든 실험에 적용된다.
[실험 규약](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/experiment-protocol.md)은 공통 로그 형식을 설명한다.
공통 파이프라인은 `python -m pipeline.probe --config CONFIG.json --run runs/UNIQUE_ID`로 실행한다.
환경은 `requirements-research.txt`를 참고해서 PC에 마련한다.
실험 설정과 해석은 각 실험 브랜치에 기록한다.
이미지와 체크포인트는 Git에 포함하지 않는다.
실제 Jetson Nano 4GB에서의 검증은 아직 필요하다.
카메라 안경 실물 없이 공개 영상으로 시험하는 방법은 [YouTube 테스트 세트](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/youtube_test/README.md)에 있다.

## 초기 설계 기록

아래 내용과 기존 요구계획서는 초기 계획을 보존한 기록이다.
현재 실험의 클래스와 데이터 기준은 위 설명을 따른다.

시험장 입구에서 Jetson Nano 4GB + CSI 카메라(IMX219)로 입실자의 안경 착용 상태를 실시간 분류하는 임베디드 비전 시스템.

- 클래스: 없음 / 일반 안경 / AI(스마트) 안경
- 추론: PC 학습 → ONNX → TensorRT FP16 (JetPack 4.6)
- 출력: 개발 중 웹 스트림(SSH), 최종 USB 스피커 음성 안내

요구계획서: [docs/requirements.md](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/requirements.md)

현재 학습 상태와 발표 반영 기준: [docs/training-status.md](https://github.com/taehyeon03/ai-glasses-detector/blob/2508c2818437e9db3a0a279a7e0532f92a9ca044/docs/training-status.md)

> 판정은 감독관 보조용이다. 크롤링 이미지·얼굴 데이터는 이 저장소에 올리지 않는다.
