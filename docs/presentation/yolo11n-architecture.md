# M4 YOLO11n 구조

[발표 자료 목차](README.md) · [다른 모델의 구조도](model-figures.md)

![YOLO11n의 특징 추출, 해상도별 결합, 안경 검출 과정](figures/M4-yolo11n-architecture-ko.png)

[발표용 SVG](figures/M4-yolo11n-architecture-ko.svg) · [고해상도 PNG](figures/M4-yolo11n-architecture-ko.png)

## Backbone에서 P3, P4, P5가 생기는 과정

M4는 카메라 영상 전체의 가로세로 비율을 유지한 채 640×640에 맞춘다. 빈 곳은 회색 여백으로 채운다. Backbone의 stride 2 합성곱은 특징 지도의 가로와 세로를 한 번에 절반으로 줄인다. 특징 지도는 위치마다 여러 채널의 특징값을 담는 배열이다.

| 특징 지도 | 높이 × 너비 | YOLO11n Backbone 채널 수 | 입력에서 기준점 사이 간격 |
| --- | ---: | ---: | ---: |
| P3 | 80×80 | 128 | 8픽셀 |
| P4 | 40×40 | 128 | 16픽셀 |
| P5 | 20×20 | 256 | 32픽셀 |

640을 각각 8, 16, 32로 나누면 80, 40, 20이 된다. 8픽셀은 P3에서 기준점 사이의 간격이다. 한 위치가 참고하는 입력 영상의 범위는 여러 합성곱을 거치면서 더 넓어진다. [YOLO11 공식 설정](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml)

## Neck에서 확대하고 다시 줄이는 과정

1. P5의 20×20 특징을 최근접 보간으로 40×40으로 늘린다. 각 채널에서 값 하나를 2×2 영역으로 복제하는 방식이다.
2. 확대된 40×40 특징을 Backbone의 40×40 P4와 채널 방향으로 붙인다. C3k2가 붙인 특징을 섞는다.
3. 방금 만든 40×40 특징을 80×80으로 늘린다. Backbone의 P3와 붙인 뒤 C3k2를 통과시킨다. 이 결과가 Detect Head의 P3 입력이다.
4. 확대 경로의 P3를 stride 2 합성곱으로 40×40으로 줄인다. 2단계의 P4와 붙인 뒤 C3k2를 적용해 Detect Head의 P4 입력을 만든다.
5. 축소 경로의 P4를 stride 2 합성곱으로 20×20으로 줄인다. Backbone의 P5와 붙인 뒤 C3k2를 적용해 Detect Head의 P5 입력을 만든다.

최근접 보간은 이미 계산한 특징을 더 촘촘한 격자에 배치한다. Backbone에서 직접 전달한 P3와 P4가 세밀한 위치 정보를 제공한다. 가로 화살표는 해상도 사이에서 특징이 이동하는 방향을 나타낸다. 영상의 왼쪽과 오른쪽은 그대로 유지된다. [YOLO11 공식 설정](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml)

## C3k2, SPPF, C2PSA

- **C3k2**는 일부 채널을 보존하고 다른 채널은 Bottleneck을 거쳐 더 처리한다. 이후 두 경로에서 나온 특징을 합친다. 내부 C3k 옵션을 켜면 공식 구현은 Bottleneck 두 개가 든 C3k를 사용한다. 옵션을 끈 위치에서는 표준 Bottleneck을 사용한다.
- **SPPF**는 **Spatial Pyramid Pooling – Fast**다. P5에서 5×5 최대 풀링을 세 번 이어 적용한다. 입력과 중간 출력을 합쳐 같은 위치의 1×1, 5×5, 9×9, 13×13 범위에서 정보를 모은다. 20×20 크기를 유지한다.
- **C2PSA**는 채널을 나누고 한쪽에 어텐션을 적용한다. 이후 두 갈래를 합친다. 이 블록이 P5에서 위치 사이의 관계를 반영한다.

[Ultralytics 모듈 구현](https://docs.ultralytics.com/reference/nn/modules/block/)

## 6,400은 P3에서 예측을 시작하는 위치의 수

P3는 행과 열이 각각 80개라서 기준점이 6,400곳이다. 행과 열을 0부터 세면 P3의 **3행 5열**은 640×640 입력에서 **x=44, y=28**인 기준점에 대응한다. 모델은 각 기준점에서 박스의 왼쪽, 위쪽, 오른쪽, 아래쪽까지의 거리를 추정한다. 예측한 박스의 크기는 기준점 간격인 8픽셀보다 클 수 있다.

P4의 1,600곳과 P5의 400곳을 더하면 총 8,400곳에서 후보를 예측한다. M4의 기본 평가 코드는 일반 안경과 카메라 안경 중 가장 높은 점수가 나온 후보를 고른다. 그 후보의 카메라 안경 점수를 두 클래스 점수의 합으로 나눈 값이 프레임 판정에 쓰인다. [Ultralytics Detect Head](https://docs.ultralytics.com/reference/nn/modules/head/#ultralytics.nn.modules.head.Detect) · [M4 평가 코드](../../hw/comparison_onnx_runtimes.py)
