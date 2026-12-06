# 태현 · YOLO11n 단일 모델 (M4)

> **이 문서를 읽는 규칙**
> - 문서는 `<!-- SECTION:COMMON -->` 표시가 있는 "공통 기준" 부분과 `<!-- SECTION:LEGACY -->` 표시가 있는 "과거 기록" 부분으로 나뉜다.
> - 다른 모델과 비교할 때는 "공통 기준" 부분의 숫자만 쓴다.
> - "과거 기록" 부분의 숫자는 다른 평가 자료나 다른 판정 규칙으로 낸 값이다. 이 숫자를 다른 모델의 숫자와 비교하지 않는다.
> - "과거 기록" 부분의 숫자를 지금의 성능으로 인용하지 않는다.
> - 공통 기준은 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)에 있다.
> - 이 문서에는 "과거 기록" 부분이 없다. 모든 숫자는 공통 기준으로 냈다.

<!-- SECTION:COMMON -->
이 문서는 모델 비교 계획의 M4를 설명한다.
결과는 [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)으로 채점했다.

## 한눈에 보기

- 질문: "YOLO 하나로 학습하면 되지 않나?"
- 슬라이드 15는 닫힌 클래스의 일반 YOLO를 한계로 들었다. M4는 이 주장을 직접 확인한다.
- 모델 하나가 안경의 위치와 종류를 한 번에 낸다. 얼굴 검출기와 crop과 별도 분류기가 없다.
- 파라미터는 2.6M이다. 비교한 모델 중 두 번째로 작다.
- 실제 P1 재현율은 80%다. N1 오탐은 0.3%이고 경보는 0회다.

## 구조

1. 카메라 화면 전체를 640×640 letterbox로 바꾼다. 빈 곳은 회색(114)으로 채운다.
2. YOLO11n이 8,400개 anchor마다 상자 4개 값과 두 클래스의 신뢰도를 낸다.
   - 클래스 0은 `ordinary_glasses`, 클래스 1은 `camera_glasses`다.
3. 두 클래스 중 더 큰 신뢰도가 가장 높은 anchor를 하나 고른다.
4. 그 anchor에서 `camera / (camera + ordinary)`가 점수다.
5. 가장 높은 신뢰도가 0.25보다 낮으면 `low_confidence_box`로 표시한다.
   - 저장 프레임을 평가할 때는 점수를 그대로 기록한다.
   - 웹 시연에서는 신뢰도 기준을 넘긴 안경 박스가 있는 프레임만 투표에 넣는다.
   - `experiments/model_comparison_plan/README.md` 표의 "검출 실패 23%"는 이 표시의 비율이다. 그 표는 N0와 N1을 합친 1,103장으로 계산했다.

## 학습

| 항목 | 값 |
|---|---|
| 시작 가중치 | Ultralytics `yolo11n.pt` (COCO) |
| 학습 데이터 | `KTH03/camera-glasses-research-20261127` revision `0d8cef1d`, 인물 그룹 7 : 1.5 : 1.5 |
| 상자 정답 | 사람이 그린 상자가 아니다. YuNet 얼굴 기준점으로 자동으로 만든 안경 영역이다. M2 DETR과 같은 상자다. |
| 상자가 없는 사진 | 학습에서 뺐다. 평가에는 남겼다. |
| 입력 크기 | 640 |
| epoch | 30 |
| batch | 32 |
| 증강 | Ultralytics 기본값 (mosaic, HSV, scale, translate, 좌우 반전 0.5) |
| seed | 42, `deterministic=True` |
| 체크포인트 선택 | Ultralytics의 `best.pt` (validation 검출 fitness 기준), 18번째 epoch |
| test | 학습이 끝난 뒤 한 번만 평가 |
| 학습 코드 | `camera_glasses/training/single_stage_yolo.py` |
| 설정 | `configs/experiments/model_comparison_M4.json` |

```bash
python -m camera_glasses.training.single_stage_yolo --config configs/experiments/model_comparison_M4.json --runs /mnt/data/ai-glasses-research/runs
```

## 실행 기록

다섯 번 실행했다. 최종 모델은 retry4다.

| 실행 ID | 상태 | 이유 |
|---|---|---|
| `model-comparison-M4-20261203` | 실패 | 저장소 밖에서 `git rev-parse`가 실패했다 |
| `-retry1` | 실패 | Ultralytics가 쓰는 `polars` 모듈이 없었다 |
| `-retry2` | 실패 | Ultralytics가 마지막에 콜백을 한 번 더 불러서 epoch 기록이 31개가 됐다 |
| `-retry3` | 실패 | `checkpoint.pt`와 혼동행렬 그림이 없었다 |
| `-retry4` | 완료, `validate_run` valid | 위 두 문제를 고쳤다 |

- `experiments/model_comparison_plan/README.md`는 retry1의 원인을 `git rev-parse`로 적었다. 실행 폴더의 `status.json`에 따르면 그 원인은 첫 실행의 것이다.
- retry2와 retry4의 프레임 점수 2,663개는 모두 같았다.
- 체크포인트와 ONNX의 해시는 실행마다 달랐다. 파일 메타데이터의 차이로 본다. 이 원인은 확인하지 않았다.
- 가중치: 5070ti `runs/model-comparison-M4-20261203-retry4/checkpoint.pt` (sha256 `f82e416c…`)
- ONNX: 같은 폴더의 `model.onnx` (10.6MB, sha256 `db57d8e3…`)
- 과적합 판정: 과적합과 미수렴에 모두 걸렸다. validation loss가 22 epoch 뒤에 45% 올랐고, 마지막 7 epoch에서 77% 내려갔다.

## Nano에서 실행하는 방법

- 실행 코드는 `hw/comparison_onnx_runtimes.py`의 `SingleStageYoloRuntime`이다.
- 실제 N1 프레임 100장에서 PC 점수와의 차이는 0.0이었다.
- 카메라 화면 서비스에서 "M4 · YOLO11n 단일 모델"로 고를 수 있다.
- Nano 번들: `~/camera-glasses/nano-m4-yolo11n` (`model.onnx`, `config.json`)
- 저장 프레임 57장으로 TensorRT FP16을 검증했다. 전체 처리 p50은 CPU 415.3ms에서 GPU 73.2ms로 줄었다. [GPU 측정 원본](../../experiments/efficient_part_evaluation/results/nano-gpu-matrix/m4.json)
- 웹 서비스에서 M4를 GPU로 실행할 때는 `--direct-trt`를 사용한다. 번들의 `device-validation.json`에 GPU 측정 원본의 `engine_sha256` 값을 `tensorrt_engine_sha256`으로 기록한다. 서비스는 해시가 일치하는 기존 엔진을 읽는다.
- 12월 6일 GPU 연결을 확인한 초기 웹 측정의 처리 지연 중앙값은 69.2ms였다. 이 확인의 투표에는 안경 박스의 신뢰도가 낮은 프레임도 들어갔다.
- 현재 웹에서 M4는 추론에 쓰인 안경 박스를 초록색으로 표시한다. 투표 모드에서 안경을 3장 연속으로 놓치면 수집을 다시 시작한다. 안경 박스가 크게 이동해도 수집을 다시 시작한다.

<!-- RESULTS:M4 -->
공통 기준 결과 (M4)

| 항목 | 값 |
|---|---|
| 기준 이름 | M4r4-yolo11n-single-stage-retry4 |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.998 / 0.1% / 99.7% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.3% [0.1–0.9] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 80.0% [68.2–88.2] · 경보 클립 4/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.978 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 0 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 72.8% / 75.2% |
| τ (합성 validation FPR 5%) | 0.0209 |
| τ에서 N1 FPR / P1 Recall | 18.3% / 95.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.0107 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 5.7% / 27.6% · 16.9% |
| τ_NV에서 P1 Recall · 경보 클립 | 95.0% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 100.0% / 90.7% |
| 합성 test FPR / Recall @ τ 합성 | 2.3% / 99.9% |
| 합성 test FPR / Recall @ τ_NV | 4.5% / 100.0% |
| 파라미터 (검출기 포함) | 2.60M |
| ONNX 파일 크기 (검출기 포함) | 11 MB |
| Nano 프레임당 지연 p50 / p95 | 422 / 457 ms |
| Nano 검출 / 분류 p50 | pending / 411 ms |
| Nano 처리량 | 2.30장/초 |
| Nano 프로세스 최대 RSS | 302 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 1937 MB |
| Nano CPU 최고 온도 | 33.5 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.41 / 1.32 W |
| Nano 프레임당 에너지 | 2.35 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## Nano 카메라 연속 구동 (12월 5일)

| 항목 | 실제 카메라 · ONNX Runtime CPU |
| --- | --- |
| 프레임 수신 → 결과 갱신 | p50 664ms · p95 729ms |
| 30분 연속 동작 | 결과 2,801회 · 서비스 재시작 0회 |
| 최고 온도 | CPU 32.5°C · GPU 31.0°C |
| 전력 모드 | MAXN |
| 보드 입력 전력 | 4.64~5.64 W · 중앙값 5.20 W |

지연은 CSI 프레임을 앱이 받은 시점부터 프레임 판정을 갱신하기까지다. UI 전송 시간과 여러 프레임을 모아 최종 알림을 내는 시간은 별도로 재야 한다. 착용 정답이 없는 연속 입력으로 실행 안정성을 확인했다. [측정 기록](../../docs/presentation/data/m4-live-nano-30min-20261205.json) · [PPT용 표](../../docs/presentation/figures/M4-nano-cpu-measurements.png)

## 해석과 알려진 문제

- 학습 전 가설은 "YOLO11n 하나로 M0의 재현율에 도달하고 Nano에서 더 빠르다"였다.
- 재현율은 가설대로 M0(55%)보다 높았다(80%).
- 상자 정답이 자동 ROI라서 상자 위치의 정확도는 평가하지 않는다.
- 화면 전체를 640으로 줄이므로 멀리 있는 사람의 안경은 작아진다. 거리에 따른 성능은 재지 않았다.
- 김찬영의 Tecno 생성 영상에서 프레임 재현율이 56%였다.
- `low_confidence_box` 프레임을 판정에서 뺄지는 실제 검증 영상으로 정해야 한다.
