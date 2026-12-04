# 태현 · DINOv2-Small 부위 분류 (모델 비교의 M3, A3, Y3, C3)

> **이 문서를 읽는 규칙**
> - 문서는 `<!-- SECTION:COMMON -->` 표시가 있는 "공통 기준" 부분과 `<!-- SECTION:LEGACY -->` 표시가 있는 "과거 기록" 부분으로 나뉜다.
> - 다른 모델과 비교할 때는 "공통 기준" 부분의 숫자만 쓴다.
> - "과거 기록" 부분의 숫자는 다른 평가 자료나 다른 판정 규칙으로 낸 값이다. 이 숫자를 다른 모델의 숫자와 비교하지 않는다.
> - "과거 기록" 부분의 숫자를 지금의 성능으로 인용하지 않는다.
> - 공통 기준은 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)에 있다.

<!-- SECTION:COMMON -->
## 모델 비교에 쓴 DINO 변형 (M3, A3, Y3, C3)

이 절은 2026-12-04에 추가했다.
아래 "과거 기록"의 대표 묶음(`pilot-dinov2_frozen_mil-s42`)과 이 절의 M3는 다른 실행이다.
아래 "과거 기록"의 숫자는 허가를 확인하지 않은 YouTube 72구간과 EMA로 낸 과거 기준이다.
아래 숫자는 [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)으로 다시 채점한 결과다.

### 공통 구조

1. YuNet 얼굴 기준점(M3, A3) 또는 YOLOE 상자의 추정 눈 위치(Y3, C3)로 안경 영역을 만든다.
2. 입력 네 장을 만든다.
   - 안경 영역 전체 1장 (224×224)
   - 바깥 왼쪽, 코받침, 바깥 오른쪽 부위 3장 (각 112×112). 이 배치를 `anatomical`이라고 부른다.
3. DINOv2-Small(ViT-S/14, revision `ed25f3a3`)이 각 입력에서 16개 위치의 특징을 낸다. 이 인코더는 학습하지 않는다.
4. PartMIL 헤드(`max_prototype`)가 각 위치의 특징을 128차원으로 투영한다.
5. 클래스마다 prototype 4개와 cosine 유사도를 구한다.
6. 모든 입력과 위치 중 가장 높은 유사도를 그 클래스의 점수로 쓴다.
   - 한 위치만 카메라 prototype과 닮아도 사진 전체가 카메라 쪽으로 기운다.
   - 이 최대값은 다중 사례(multiple-instance) 감독이다. 렌즈 위치의 정답이 아니다.
7. 학습하는 파라미터는 헤드의 50,307개뿐이다. 전체는 YuNet을 포함해 약 22.2M이다.

### 공통 학습 설정

| 항목 | 값 |
|---|---|
| optimizer | AdamW, 헤드 lr 1e-3, weight decay 0.01 |
| scheduler | CosineAnnealingLR |
| epoch | 15 |
| batch | 64 |
| 체크포인트 선택 | validation macro-F1 최고 epoch. 동률이면 FPR, 그다음 loss |
| M3 증강 | 없음 (고정 특징을 미리 계산해 캐시로 학습) |
| A3, C3 증강 | 대필의 crop 흔들기와 motion blur |

### 변형별 차이

| ID | 영역을 만드는 방법 | 증강 | 번들의 실행 (5070ti `runs/`) | 선택 epoch | seed |
|---|---|---|---|---:|---|
| M3 | YuNet | 없음 | `region-proof-controls-20261130/anatomical-s42` | 7 | 42 (42–46 중) |
| A3 | YuNet | 흔들기 + blur | `detector-motion-augmentation-dino-20261203-retry1/dino-s42` | 11 | 42 |
| Y3 | YOLOE 추정 눈 위치 | 없음 | `yoloe-geometry-training-dino-seeds-20261204/dino-s43` | 9 | 43 (42–44 중) |
| C3 | YOLOE 추정 눈 위치 | 흔들기 + blur | `yoloe-crop-motion-augmentation-dino-20261204/dino-s44` | 8 | 44 (42–44 중) |

### 공통 결과의 해석

- 네 모델 모두 합성 test macro-F1이 0.97–0.98이다.
- 실제 Nano 일반 안경(N1)에서는 M3 62%, A3 78%, C3 44%, Y3 14%가 오탐이었다.
- 생성 영상의 재현율은 90% 이상이다. 그러나 오탐이 많아서 이 재현율은 대부분의 입력을 카메라 안경으로 판정한 결과일 수 있다.
- 최대값 헤드가 한 위치의 우연한 유사도에 민감하다는 가설이 있다. 이 가설은 따로 검증하지 않았다.
- 평균이나 top-k 헤드의 번들도 있다(`nano-dino-mean-*`, `nano-dino-top*`). 그 결과는 [dino_pooling](../../experiments/dino_pooling/README.md)에 있다.

### M3 · 기준 DINO

<!-- RESULTS:M3 -->
공통 기준 결과 (M3)

| 항목 | 값 |
|---|---|
| 기준 이름 | M3-dino-max-s42 |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.971 / 1.5% / 95.6% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 1.9% [0.5–6.7] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 62.2% [59.2–65.2] · 경보 40회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 71.7% [59.2–81.5] · 경보 클립 4/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.808 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 30 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 97.6% / 94.2% |
| τ (합성 validation FPR 5%) | 0.135 |
| τ에서 N1 FPR / P1 Recall | 82.1% / 80.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 28.7% [26.0–31.6] · 8회 · 5.9% |
| τ_NV (NV FPR 5%) | 0.904 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 1.0% / 28.6% · 7.2% |
| τ_NV에서 P1 Recall · 경보 클립 | 55.0% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 92.0% / 82.3% |
| 합성 test FPR / Recall @ τ 합성 | 3.2% / 97.6% |
| 합성 test FPR / Recall @ τ_NV | 0.3% / 92.1% |
| 파라미터 (검출기 포함) | 22.16M |
| ONNX 파일 크기 (검출기 포함) | 89 MB |
| Nano 프레임당 지연 p50 / p95 | 1107 / 1329 ms |
| Nano 검출 / 분류 p50 | 38 / 1059 ms |
| Nano 처리량 | 0.88장/초 |
| Nano 프로세스 최대 RSS | 437 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 1898 MB |
| Nano CPU 최고 온도 | 37.0 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.23 / 1.35 W |
| Nano 프레임당 에너지 | 5.94 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

### A3 · DINO + 대필 증강

- 실험 설명: [detector_motion_augmentation](../../experiments/detector_motion_augmentation/README.md)
- 첫 실행(`detector-motion-augmentation-dino-20261203`)은 중단(stopped)됐고 retry1이 완료됐다. 첫 실행도 지우지 않았다.

<!-- RESULTS:A3 -->
공통 기준 결과 (A3)

| 항목 | 값 |
|---|---|
| 기준 이름 | A3-dino-motion-aug |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.977 / 1.3% / 96.7% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 1.0% [0.2–5.2] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 77.8% [75.1–80.2] · 경보 27회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 76.7% [64.6–85.6] · 경보 클립 4/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.800 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 30 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 97.6% / 94.7% |
| τ (합성 validation FPR 5%) | 0.197 |
| τ에서 N1 FPR / P1 Recall | 91.6% / 81.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 35.3% [32.4–38.3] · 16회 · 9.9% |
| τ_NV (NV FPR 5%) | 0.924 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 0.0% / 33.0% · 13.1% |
| τ_NV에서 P1 Recall · 경보 클립 | 61.7% · 3/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 89.6% / 84.1% |
| 합성 test FPR / Recall @ τ 합성 | 2.8% / 98.7% |
| 합성 test FPR / Recall @ τ_NV | 0.0% / 91.7% |
| 파라미터 (검출기 포함) | 22.16M |
| ONNX 파일 크기 (검출기 포함) | 89 MB |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

### Y3 · YOLOE 영역에서 학습한 DINO

- 실험 설명: [glasses_box_crop](../../experiments/glasses_box_crop/README.md)

<!-- RESULTS:Y3 -->
공통 기준 결과 (Y3)

| 항목 | 값 |
|---|---|
| 기준 이름 | Y3-dino-yoloe-geometry |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.983 / 2.3% / 98.8% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 13.8% [11.8–16.1] · 경보 3회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 48.3% [36.2–60.7] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.830 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 24 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 76.0% / 90.7% |
| τ (합성 validation FPR 5%) | 0.184 |
| τ에서 N1 FPR / P1 Recall | 34.4% / 51.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 5.9% [4.6–7.5] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.535 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 0.0% / 12.6% · 0.9% |
| τ_NV에서 P1 Recall · 경보 클립 | 48.3% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 75.2% / 90.3% |
| 합성 test FPR / Recall @ τ 합성 | 4.8% / 99.7% |
| 합성 test FPR / Recall @ τ_NV | 2.0% / 98.7% |
| 파라미터 (검출기 포함) | 24.81M |
| ONNX 파일 크기 (검출기 포함) | 100 MB |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

### C3 · YOLOE 영역 + 대필 증강 DINO

- 실험 설명: [yoloe_crop_motion_augmentation](../../experiments/yoloe_crop_motion_augmentation/README.md)
- DINO에서 두 변경을 함께 쓴 조건만 세 seed 모두 과적합 판정을 받지 않았다.

<!-- RESULTS:C3 -->
공통 기준 결과 (C3)

| 항목 | 값 |
|---|---|
| 기준 이름 | C3-dino-yoloe-motion-aug |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.980 / 0.9% / 96.9% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 1.0% [0.2–5.2] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 44.1% [41.0–47.2] · 경보 22회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 55.0% [42.5–66.9] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.901 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 24 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 92.0% / 96.9% |
| τ (합성 validation FPR 5%) | 0.183 |
| τ에서 N1 FPR / P1 Recall | 67.6% / 61.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 43.2% [40.2–46.3] · 25회 · 21.7% |
| τ_NV (NV FPR 5%) | 0.963 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 0.0% / 7.7% · 0.0% |
| τ_NV에서 P1 Recall · 경보 클립 | 46.7% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 48.8% / 72.1% |
| 합성 test FPR / Recall @ τ 합성 | 3.2% / 99.5% |
| 합성 test FPR / Recall @ τ_NV | 0.0% / 84.7% |
| 파라미터 (검출기 포함) | 24.81M |
| ONNX 파일 크기 (검출기 포함) | 100 MB |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

<!-- SECTION:LEGACY -->
## 과거 기록 (공통 기준 이전 · 다른 모델과 비교하지 않는다)

이 부분은 2026-12-04 이전의 기록이다.
여기의 숫자는 공통 기준과 다른 평가 자료나 판정 규칙으로 냈다.
어떤 기준이 달랐는지는 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)의 2절에 있다.
실행 ID와 해시와 명령은 기록 그대로 둔다.

과거 기록의 대표 묶음은 `pilot-dinov2_frozen_mil-s42`이다. 이 묶음은 공통 기준의 M3(`dino-max-s42`)와 다른 실행이다. 과거 기록의 YouTube 72구간은 사용 허가를 확인하지 않은 자료라서 새 평가에 쓰지 않는다.

> 묶음 이름: **`pilot-dinov2_frozen_mil-s42`** (mode `dinov2_frozen_mil`, seed 42)
> Jetson Nano 1순위 모델입니다 ([hw/JETSON.md](../../hw/JETSON.md)).

### 왜 이 버전인가

DINOv2 계열 중 공개 영상에서 가장 높고, 이미 ONNX → Nano 묶음 경로가 있는 버전입니다.

| 평가 | 결과 |
| --- | --- |
| 합성 테스트 1,500장 macro-F1 | 97.07% |
| YouTube 72구간 macro-F1 | **91.11%** (일반 오탐 0/24, 카메라 탐지 42/48) |
| 같은 72구간 · MobileCLIP 파인튜닝 | 51.85% (비교용) |

같은 구조의 다른 분류 헤드도 비교했습니다. 아직 ONNX 묶음은 없습니다.

| 버전 | 특징 | 결과 |
| --- | --- | --- |
| `dino-max-s42` (최대값 prototype) | 정면 성능 최고 | YouTube 정면 37구간 94.17%, 제공 영상 정면 7구간 100% |
| `dino-mean` (평균 특징 선형) | seed 편차 최소 | 5 seed 72구간 89.43% ± 0.62 |

다음 후보로는 `dino-max-s42`를 ONNX로 내보내 같은 Nano 절차로 시험하는 것을 권합니다.

### 구성

1. YuNet 얼굴 기준점으로 안경 영역과 좌·중앙·우 세 부위를 자릅니다 (가로 영상은 letterbox).
2. DINOv2-Small(ViT-S/14) 특징은 고정하고 부위 분류 헤드만 학습합니다.
3. 영상에서는 초당 5장, 2초 구간, EMA alpha 0.3, 임계값 0.5로 판정합니다.

### 코드와 설정

| 역할 | 위치 |
| --- | --- |
| 학습 | `python -m camera_glasses.training.teacher_student --config configs/experiments/teacher_student_comparison.json` |
| 설정 | [teacher_student_comparison.json](../../configs/experiments/teacher_student_comparison.json) |
| PC 추론 (ONNX) | `camera_glasses/inference/` |
| Nano 묶음 변환 | `scripts/make_nano_bundle.py` |
| Nano 실행 | [hw/](../../hw/README.md) (`hw.run_detector`) |

### 근거 실험

| 실험 | 내용 |
| --- | --- |
| [teacher_student](../../experiments/teacher_student/README.md) | 이 묶음을 학습하고 72구간을 평가한 원래 실험 |
| [dino_input_regions](../../experiments/dino_input_regions/README.md) | 전체 사진 · 안경 영역 · 세 부위 입력 비교 |
| [region_proof_controls](../../experiments/region_proof_controls/README.md) | 위치 대조와 최대값/평균 선형 헤드 비교 |
| [ema_decisions](../../experiments/ema_decisions/README.md) | EMA 시간 판정 규칙 |
| [youtube_frontal_evaluation](../../experiments/youtube_frontal_evaluation/README.md) | 정면 구간 평가 |
| [worn_video_evaluation](../../experiments/worn_video_evaluation/README.md) | 직접 촬영한 착용 영상 평가 |

### 가중치 위치

가중치는 Git에 없습니다.
학습 PC의 `~/.local/share/ai-glasses-models/pilot-dinov2_frozen_mil-s42` 묶음을 사용합니다.
Nano용 묶음은 `scripts/make_nano_bundle.py`로 만든 `nano-dinov2-s42`입니다.
받는 방법은 [모델별 가중치와 실행 안내](../../docs/guides/model_handoff.md#태현--yunet과-dinov2mobilenet)에 있습니다.
