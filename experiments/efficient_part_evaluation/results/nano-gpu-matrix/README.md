# Jetson Nano에서 남은 모델의 GPU 검증

Jetson Nano 4GB에서 TensorRT 8.2.1로 엔진을 빌드한다. 모델별 빌드 상한은 900초다. 엔진과 연산 선택 캐시는 Nano에 저장한다. 증류 MobileNet에는 A1의 캐시를 재사용했다.

성공한 모델의 CPU 및 GPU 실행은 같은 저장 프레임 57장으로 비교한다. 기본적으로 5프레임을 워밍업에 쓰고 두 백엔드의 실행 순서를 교차한다. 이 시간에는 웹 전송과 영상의 여러 프레임을 모아 경고하기까지의 대기 시간이 들어가지 않는다.

DETR은 불리언 Gather의 입출력에 자료형 변환을 넣었다. 부위 결합 모델은 부위 픽셀의 입력 자료형을 float32로 바꿨다. 수정 전후에 동일한 CPU 입력을 재실행해 출력을 비교했다. DINOv2는 정적 연산을 접은 기존 버전을 썼다. [DETR 검사](detr-parity.json) · [부위 결합 검사](parts-parity.json) · [DINOv2 검사](dino-folded-cpu-parity.json)

증류 MobileNet은 엔진을 약 20초 만에 생성했다. CPU와 GPU에서 57프레임의 판정이 같았다. [증류 MobileNet 실측](distilled.json)

L1 엔진은 374.1초에 만들어졌다. L1 모델 추론 p50은 CPU 182.9ms와 GPU 90.7ms였다. 영상 경로의 얼굴 검출은 두 경우 모두 CPU를 사용했다. 기존 L1 임계값에서 57프레임의 판정 차이는 0건이었다. [L1 실측](l1.json)

A1과 L1을 함께 GPU에서 실행했을 때 조건부 판정 경로의 p50은 47.2ms였다. 같은 조건에서 모델 본체를 CPU로 실행한 p50은 62.8ms였다. p95는 CPU 301.3ms에서 GPU 158.3ms로 줄었다. L1을 요청한 프레임의 수는 두 경로에서 6개였고, 호출 또는 판정에 차이가 없었다. [A1과 조건부 L1 실측](a1-conditional-l1.json)

기본 YOLO11n의 전체 처리 p50은 CPU 415.3ms, GPU 73.2ms였다. 3클래스 YOLO11n에서 부품 검사를 포함한 전체 처리 p50은 CPU 414.6ms, GPU 73.8ms였다. 640 입력을 사용했다. 두 모델 모두 임계값 0.20과 0.50에서 CPU와 GPU의 프레임 판정이 같았다. 기본 모델 엔진은 약 404초에 생성했다. 3클래스 모델은 동일한 Nano의 캐시를 재사용해 약 82초 만에 생성했다. [기본 YOLO11n 실측](m4.json) · [3클래스 YOLO11n 실측](joint-yolo.json)

YOLOE의 안경 검출과 재현 MobileCLIP 분류를 모두 GPU로 실행했다. 전체 p50은 CPU 1,090.7ms에서 GPU 278.1ms로 줄었다. 임계값 0.50에서 57프레임 중 1프레임의 판정이 달랐다. 임계값 0.40에서 판정 차이는 없었다. 전체 화면 MobileCLIP의 p50은 CPU 547.3ms에서 GPU 187.1ms로 줄었다. 이 모델은 두 임계값에서 판정 차이가 없었다. [재현 YOLOE+MobileCLIP 실측](m0r.json) · [전체 화면 MobileCLIP 실측](m5.json)

## Nano에서 실행한 전체 경로

| 모델 | CPU p50 / p95 (ms) | GPU p50 / p95 (ms) | GPU 설정 |
| --- | ---: | ---: | --- |
| [동작 증강 MobileNet (A1)](../nano-a1-fp16/benchmark.json) | 66.4 / 87.4 | 52.5 / 94.2 | FP16 |
| [부품 정보를 증류한 MobileNet](distilled.json) | 64.0 / 82.7 | 50.9 / 76.0 | FP16 |
| [부위 결합 모델](parts-gate-folded-original-cpu.json) | 104.6 / 123.7 | 66.2 / 93.4 | FP16 |
| [L1 부품 검출](l1.json) | 240.3 / 264.9 | 147.3 / 208.3 | FP16 |
| [동작 증강 MobileNet과 조건부 L1](a1-conditional-l1.json) | 62.8 / 301.3 | 47.2 / 158.3 | FP16 |
| [기본 YOLO11n (M4)](m4.json) | 415.3 / 462.6 | 73.2 / 104.2 | FP16 |
| [부품 클래스를 추가한 YOLO11n](joint-yolo.json) | 414.6 / 443.1 | 73.8 / 101.9 | FP16 |
| [DINOv2](dino-linked-original-cpu.json) | 1089.5 / 1182.1 | 250.9 / 576.0 | FP16 |
| [DETR](detr-static-flatten-original-cpu.json) | 892.4 / 983.9 | 198.4 / 442.4 | FP16 |
| [대필의 YOLOE와 학습한 MobileCLIP](m0-folded-fp32.json) | 1064.3 / 1198.4 | 259.4 / 406.8 | YOLOE FP16 · 분류기 FP32 |
| [재현 YOLOE와 MobileCLIP](m0r.json) | 1090.7 / 1162.1 | 278.1 / 379.9 | FP16 |
| [전체 화면 MobileCLIP](m5.json) | 547.3 / 809.3 | 187.1 / 288.4 | FP16 |
| YOLOE와 CLIP ViT-B/32 | — | — | Nano 메모리 부족으로 엔진 빌드 중단 |

얼굴을 찾는 단계에 이미 GPU를 쓴 실행은 CPU 열에서도 같은 얼굴 검출을 유지했다. 상세 결과에 단계별 백엔드를 적었다.

- DINOv2의 변환에는 Nano 작업 폴더에 둔 CUDA 라이브러리 이름 연결을 사용했다. CPU 비교에는 원래 ONNX를 사용했다.
- DETR에서는 모양이 고정된 Flatten 두 곳을 같은 모양의 Reshape로 바꿨다. CPU에서 확인한 출력 차이는 0이었다. Nano의 57장 평가에서 임계값 0.40에서 1장이 달랐고 0.50에서 모두 같았다. [변환 후 CPU 대조](detr-static-flatten-parity.json)
- 대필의 MobileCLIP은 FP16에서 유한하지 않은 점수가 관측됐다. 분류기를 FP32로 생성한 뒤 같은 입력으로 다시 평가했다. 이때 임계값 0.40에서 1장이 달랐고 0.50에서 모두 같았다.
- CLIP ViT-B/32는 가중치를 약 352MB에서 176MB로 줄였다. 이전 파서가 요구하는 Clip 연산의 입력은 float32로 유지했다. 이 버전도 Nano 엔진을 만드는 동안 Linux가 메모리 부족으로 프로세스를 종료했다. [정밀도 변환 후 CPU 대조](m6-half-compat-parity.json) · [Nano 메모리 로그](m6-nano-memory-log.txt)
- 모든 성공한 수치는 임계값을 다시 고르지 않고 저장 프레임에서 측정했다. 실제 카메라 연속 구동 수치는 별도 기록에 있다. [M4의 30분 실측](https://github.com/taehyeon03/ai-glasses-detector/blob/main/docs/presentation/data/m4-live-nano-30min-20261205.json)
