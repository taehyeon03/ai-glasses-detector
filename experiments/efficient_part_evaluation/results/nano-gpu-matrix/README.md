# Jetson Nano에서 남은 모델의 GPU 검증

Jetson Nano 4GB에서 TensorRT 8.2.1로 엔진을 빌드한다. 모델별 빌드 상한은 900초다. 엔진과 연산 선택 캐시는 Nano에 저장한다. 증류 MobileNet에는 A1의 캐시를 재사용했다.

성공한 모델의 CPU 및 GPU 실행은 같은 저장 프레임 57장으로 비교한다. 기본적으로 5프레임을 워밍업에 쓰고 두 백엔드의 실행 순서를 교차한다. 이 시간에는 웹 전송과 영상의 여러 프레임을 모아 경고하기까지의 대기 시간이 들어가지 않는다.

DETR은 불리언 Gather의 입출력에 자료형 변환을 넣었다. 부위 결합 모델은 부위 픽셀의 입력 자료형을 float32로 바꿨다. 수정 전후에 동일한 CPU 입력을 재실행해 출력을 비교했다. DINOv2는 정적 연산을 접은 기존 버전을 썼다. [DETR 검사](detr-parity.json) · [부위 결합 검사](parts-parity.json) · [DINOv2 검사](dino-folded-cpu-parity.json)

증류 MobileNet은 엔진을 약 20초 만에 생성했다. CPU와 GPU에서 57프레임의 판정이 같았다. [증류 MobileNet 실측](distilled.json)

L1 엔진은 374.1초에 만들어졌다. L1 모델 추론 p50은 CPU 182.9ms와 GPU 90.7ms였다. 영상 경로의 얼굴 검출은 두 경우 모두 CPU를 사용했다. 기존 L1 임계값에서 57프레임의 판정 차이는 0건이었다. [L1 실측](l1.json)

A1과 L1을 함께 GPU에서 실행했을 때 조건부 판정 경로의 p50은 47.2ms였다. 같은 조건에서 모델 본체를 CPU로 실행한 p50은 62.8ms였다. p95는 CPU 301.3ms에서 GPU 158.3ms로 줄었다. L1을 요청한 프레임의 수는 두 경로에서 6개였고, 호출 또는 판정에 차이가 없었다. [A1과 조건부 L1 실측](a1-conditional-l1.json)

기본 YOLO11n의 전체 처리 p50은 CPU 415.3ms, GPU 73.2ms였다. 3클래스 YOLO11n에서 부품 검사를 포함한 전체 처리 p50은 CPU 414.6ms, GPU 73.8ms였다. 640 입력을 사용했다. 두 모델 모두 임계값 0.20과 0.50에서 CPU와 GPU의 프레임 판정이 같았다. 기본 모델 엔진은 약 404초에 생성했다. 3클래스 모델은 동일한 Nano의 캐시를 재사용해 약 82초 만에 생성했다. [기본 YOLO11n 실측](m4.json) · [3클래스 YOLO11n 실측](joint-yolo.json)

YOLOE의 안경 검출과 재현 MobileCLIP 분류를 모두 GPU로 실행했다. 전체 p50은 CPU 1,090.7ms에서 GPU 278.1ms로 줄었다. 임계값 0.50에서 57프레임 중 1프레임의 판정이 달랐다. 임계값 0.40에서 판정 차이는 없었다. 전체 화면 MobileCLIP의 p50은 CPU 547.3ms에서 GPU 187.1ms로 줄었다. 이 모델은 두 임계값에서 판정 차이가 없었다. [재현 YOLOE+MobileCLIP 실측](m0r.json) · [전체 화면 MobileCLIP 실측](m5.json)
