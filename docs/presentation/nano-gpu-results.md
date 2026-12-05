# Jetson Nano GPU 실측

Jetson Nano 4GB의 TensorRT 8.2.1에서 저장 프레임 57장을 사용했다. 같은 입력을 CPU와 GPU 경로에 넣어 프레임마다 점수를 얻기까지의 처리 시간을 비교했다. 각 모델의 얼굴 검출과 입력 준비가 있는 경우 그 비용을 포함했다. 일부 모델은 두 경로에서 얼굴 검출을 GPU로 고정했다. 웹 전송과 여러 프레임을 모아 경고하는 시간은 별도다. [모든 구성의 측정값과 조건](../../experiments/efficient_part_evaluation/results/nano-gpu-matrix/README.md#nano에서-실행한-전체-경로)

| PPT에 넣을 대표 모델 | CPU p50 / p95 (ms) | GPU p50 / p95 (ms) |
| --- | ---: | ---: |
| A1 + 조건부 L1 | 62.8 / 301.3 | 47.2 / 158.3 |
| 기본 YOLO11n (M4) | 415.3 / 462.6 | 73.2 / 104.2 |
| 부품을 함께 검출하는 YOLO11n | 414.6 / 443.1 | 73.8 / 101.9 |
| DETR | 892.4 / 983.9 | 198.4 / 442.4 |
| DINOv2 | 1,089.5 / 1,182.1 | 250.9 / 576.0 |
| 대필의 YOLOE + MobileCLIP | 1,064.3 / 1,198.4 | 259.4 / 406.8 |

대필 모델은 YOLOE를 FP16으로 실행하고 MobileCLIP은 FP32로 실행했다. YOLOE + CLIP ViT-B/32는 Nano의 메모리 부족으로 GPU 엔진을 만들지 못했다. [메모리 로그](../../experiments/efficient_part_evaluation/results/nano-gpu-matrix/m6-nano-memory-log.txt)

**발표 문구** · “저장 프레임을 Nano에서 처리했을 때 기본 YOLO11n의 p95는 GPU에서 104.2 ms였습니다. DETR과 DINOv2의 p95는 442.4 ms와 576.0 ms였습니다. 5 fps의 프레임당 예산인 200 ms와 비교하면 모델에 따라 느린 프레임의 처리 시간이 크게 달랐습니다.”

M4는 실제 카메라에서 CPU로 30분간 별도 측정했다. 프레임을 받은 시점부터 결과 갱신까지 p50은 664 ms였고 p95는 729 ms였다. 재시작은 0회였다. [PPT용 30분 측정 표](figures/M4-nano-cpu-measurements.png) · [30분 측정 원본](data/m4-live-nano-30min-20261205.json)
