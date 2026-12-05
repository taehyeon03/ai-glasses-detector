# Nano TensorRT 그래프 검사

Jetson Nano의 TensorRT 8.2.1.9에서 ONNX 그래프를 직접 검사했다. 검사 파일에는 모델 SHA-256과 TensorRT가 읽은 입력 및 오류를 남겼다.

| 모델 | 파서 결과 |
| --- | --- |
| 대필 MobileCLIP 분류기 | 통과 |
| 재현 MobileCLIP 분류기 | 통과 |
| CLIP B/32 분류기 | 통과 |
| YOLOE 안경 검출기 | 통과 |
| DETR | 불리언 입력을 받는 Gather에서 중단 |
| DINOv2 원본 | 임베딩 Reshape의 상수 자료형 처리에서 중단 |
| 정적 연산을 정리한 DINOv2 | 통과 |
| 부위 결합 | 입력 자료형 처리에서 중단 |

파서 통과는 그래프를 읽었다는 뜻이다. 엔진을 생성하고 실제 프레임에서 GPU 추론까지 완료해야 GPU 지연을 기록할 수 있다.

A1과 증류 MobileNet의 원본은 uint8 입력을 받는다. 두 모델 모두 입력 직후 픽셀을 float32로 변환한다. ONNX 입력을 float32로 바꾸고 같은 0–255 픽셀값을 넣었다. CPU ONNX Runtime에서 모델당 10개 입력을 대조했을 때 최대 출력 차이는 0이었다.

| GPU 실행 시도 | 장치에서 확인한 종료 지점 |
| --- | --- |
| A1 및 증류 MobileNet 원본 | uint8 입력 파싱에서 종료 |
| A1 및 증류 MobileNet float32 입력 | 엔진을 생성하는 동안 각 120초 제한에 도달 |
| L1 | 엔진을 생성하는 동안 120초 제한에 도달 |

이번 시도에서 생성된 엔진과 새 GPU 지연 값은 없다. ONNX 파서 결과와 엔진 생성을 따로 기록했다. 카메라 서비스는 테스트 뒤 기본 MobileNet으로 복구했다.

후속 A1 실험에서는 빌드 제한을 늘려 FP16 엔진을 만들었다. [A1 GPU 실측](../nano-a1-fp16/README.md)
