# 같은 사진으로 기본 분류 모델 비교

이 실험은 각 사전학습 모델의 이미지 표현을 비교한다.
안경 검출의 영향을 없애기 위해 전체 사진을 여섯 모델에 준다.
사진은 종횡비를 유지하고 224×224로 맞춘다.
각 모델에 필요한 픽셀 정규화를 적용한다.
사전학습 가중치는 고정한다.
모델마다 같은 구조의 이진 선형 분류기를 학습한다.
분류기에는 학습 분할에서 계산한 특징의 평균과 표준편차를 적용한다.
YOLO11n은 분류 가중치를 사용한다.
DETR은 인코더의 공간 특징을 사용한다.
DETR의 객체 쿼리와 YOLOE 검출은 별도의 시스템 비교에서 평가한다.

기존 학습 7,000장과 검증 1,500장과 테스트 1,500장의 분할을 유지한다.
안경 위치 라벨을 요구하지 않는다.
학습 증강은 사용하지 않는다.
시드 42와 43과 44에서 같은 15 epoch 예산을 적용한다.
검증 Macro-F1이 가장 높은 epoch를 선택한다.
동점이면 일반 안경 오탐률을 비교하고 다시 동점이면 검증 손실을 비교한다.
세 시드의 테스트 Macro-F1 평균과 표준편차를 보고한다.
이 실험의 데이터에는 동일한 제품이 여러 분할에 등장한다.

## 실행

```bash
python -m camera_glasses.training.common_classification_baseline \
  --config configs/experiments/common_classification_baseline.json \
  --out /path/to/runs/common-classification-baseline
```

설정에서 이미지 캐시의 메타데이터와 사전학습 가중치 경로를 지정한다.
YOLO11n과 MobileCLIP을 실행하려면 Ultralytics 패키지와 Apple의 MobileCLIP 소스가 필요하다.
인코더는 CUDA에서 실행한다.
선형 분류기는 CPU에서 학습한다.
각 실행은 체크포인트 및 단계별 손실과 분할별 지표를 보존한다.
