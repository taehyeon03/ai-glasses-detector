# 태현 · YOLOE 안경 crop + CLIP 계열 분류기 (M0r, M5, M6, M6z)

> **이 문서를 읽는 규칙**
> - 문서는 `<!-- SECTION:COMMON -->` 표시가 있는 "공통 기준" 부분과 `<!-- SECTION:LEGACY -->` 표시가 있는 "과거 기록" 부분으로 나뉜다.
> - 다른 모델과 비교할 때는 "공통 기준" 부분의 숫자만 쓴다.
> - "과거 기록" 부분의 숫자는 다른 평가 자료나 다른 판정 규칙으로 낸 값이다. 이 숫자를 다른 모델의 숫자와 비교하지 않는다.
> - "과거 기록" 부분의 숫자를 지금의 성능으로 인용하지 않는다.
> - 공통 기준은 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)에 있다.
> - 이 문서에는 "과거 기록" 부분이 없다. 모든 숫자는 공통 기준으로 냈다.

<!-- SECTION:COMMON -->
이 문서는 모델 비교 계획의 M0r, M5, M6, M6z를 설명한다.
네 모델은 같은 학습 코드와 같은 레시피를 쓴다.
모델마다 한 가지 조건만 다르다.
결과는 [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)으로 채점했다.
비교 실험 전체의 설명은 [model_comparison_plan](../../experiments/model_comparison_plan/README.md)에 있다.

## 한눈에 보기

| ID | 이름 | M0r과 다른 점 | 한 줄 결과 |
|---|---|---|---|
| M0 | 대필 YOLOE + MobileCLIP-S0 | 대필이 직접 학습한 원본이다 | [대필 모델 카드](../daepil_yoloe_mobileclip/README.md)에 있다 |
| M0r | 우리 코드로 재현한 M0 | 기준 | 오탐은 0%다. 실제 카메라 안경 재현율은 45%다. |
| M5 | MobileCLIP-S0, crop 없음 | 2·3단계에서 crop 대신 전체 화면을 쓴다 | 실제 재현율이 18%로 떨어졌다. |
| M6 | CLIP ViT-B/32 | 분류기를 MobileCLIP-S0에서 CLIP ViT-B/32로 바꿨다 | 모든 모델 중 균형이 가장 좋다. |
| M6z | CLIP ViT-B/32, 학습 없음 | 학습을 하지 않았다 (zero-shot) | 실제 AUROC가 0.43으로 우연보다 낮다. |

## 공통 구조

1. YOLOE-26n-seg가 640×640 letterbox 입력에서 안경 상자를 하나 찾는다.
   - 대필 번들의 `yoloe-26n-seg.onnx`를 그대로 쓴다. 프롬프트는 `eyeglasses`다.
   - 신뢰도가 가장 높은 상자를 고른다. 신뢰도가 0.15보다 낮으면 상자가 없다고 본다.
2. 상자의 긴 변을 20% 넓힌 정사각형으로 자른다.
   - 상자가 없으면 전체 화면을 쓴다. 이 경우 `reason`은 `full_frame_fallback`이다.
3. 자른 이미지를 분류기 입력 크기로 바꾼다.
   - MobileCLIP-S0: 짧은 변 256으로 bilinear 축소, 가운데 256×256, 0–1 범위
   - CLIP ViT-B/32: 짧은 변 224로 bicubic 축소, 가운데 224×224, CLIP 평균과 표준편차로 정규화
4. 이미지 인코더의 특징과 두 텍스트 프롬프트의 특징으로 cosine 유사도를 구한다.
5. 유사도에 logit scale(최대 100)을 곱해 두 클래스의 logit을 만든다.
6. softmax의 카메라 안경 확률이 점수다.

텍스트 인코더는 학습하지 않는다.
프롬프트의 텍스트 특징은 학습 전에 한 번 계산해서 고정한다.
Nano용 ONNX에는 이 텍스트 특징이 상수로 들어 있다.

## 공통 학습 레시피

대필의 M0 증거 묶음에서 읽은 3단계를 그대로 따른다.

| 단계 | 입력 | 이미지 수 | lr | epoch | 증강 |
|---|---|---:|---:|---:|---|
| 1 pilot | 전체 화면 | train 7,000장 | 3e-5 | 1 | 없음 |
| 2 jitter_crop | YOLOE crop (M5는 전체 화면) | 1,000장 표본 | 1e-5 | 1 | crop 흔들기 |
| 3 motion_blur | 2단계와 같음 | 같은 1,000장 | 1e-5 | 1 | crop 흔들기 + 가로 motion blur (확률 0.5) |

- optimizer는 AdamW다. weight decay는 0.01이다.
- batch는 24다. 학습 중에는 bfloat16 autocast를 쓴다.
- 이미지 인코더 전체를 학습한다.
- 1,000장 표본은 클래스별 500장이다. `random.Random(42)`로 뽑았다.
- 대필과 같은 규칙이지만 행 순서가 달라서 같은 1,000장은 아니다.
- crop 흔들기는 중심을 crop 한 변의 ±5% 안에서 옮기고, 크기를 92–120%로 바꾼다.
- 체크포인트를 고르지 않는다. 마지막 3단계의 가중치를 쓴다. M0과 같은 규칙이다.
- test는 마지막에 한 번만 평가한다.
- 학습 데이터: `KTH03/camera-glasses-research-20261127` revision `0d8cef1d`
- seed: 42

학습 명령은 아래와 같다.

```bash
python -m camera_glasses.training.clip_view_comparison --config configs/experiments/model_comparison_M6.json --runs /mnt/data/ai-glasses-research/runs
```

다른 모델은 설정 파일만 바꾼다.

| ID | 설정 파일 | 실행 ID (5070ti `runs/`) |
|---|---|---|
| M0r | `configs/experiments/model_comparison_M0r.json` | `model-comparison-M0r-20261203` |
| M5 | `configs/experiments/model_comparison_M5.json` | `model-comparison-M5-20261203` |
| M6 | `configs/experiments/model_comparison_M6.json` | `model-comparison-M6-20261203` |
| M6z | `configs/experiments/model_comparison_M6_zero_shot.json` | `model-comparison-M6_zero_shot-20261203-retry2` |

M6z의 첫 두 실행은 실패했다.
- 첫 실행: transformers 5가 텍스트 특징을 출력 객체로 돌려줘서 `.float()`에서 멈췄다.
- retry1: 학습이 없는 실행에서 `evaluation.png`를 만들지 않아 기록 검사에서 멈췄다.
- 실패한 실행도 `runs/`에 남겼다.

## Nano에서 실행하는 방법

Nano에는 PyTorch가 없다.
그래서 학습한 모델을 ONNX로 바꿔서 실행한다.

```bash
python -m tools.export.clip_comparison_onnx --run /mnt/data/ai-glasses-research/runs/model-comparison-M6-20261203 --out <번들 폴더>
```

- 번들에는 `classifier.onnx`와 `yoloe-26n-seg.onnx`와 `bundle.json`이 들어 있다.
- opset은 13이다. Nano의 ONNX Runtime 1.10과 TensorRT 8.2가 읽을 수 있는 버전이다.
- 변환할 때 PyTorch와 ONNX의 출력을 비교한다. 확률 차이가 0.005를 넘으면 실패로 끝난다.
- Nano 실행 코드는 `hw/comparison_onnx_runtimes.py`의 `ClipCropRuntime`이다.
- 실제 N1 프레임 100장에서 Nano 실행 코드의 점수를 PC 프레임 로그와 비교했다.
  - M6: 최대 차이 0.00104, 0.5 기준 판정이 바뀐 프레임 0장
  - M0r: 최대 차이 0.0001, 판정이 바뀐 프레임 0장
- M0r의 첫 변환은 무작위 입력에서 확률 차이가 0.0011이라 1e-3 기준에서 실패했다.
  - 그 결과는 5070ti `nano-bench-20261204/bundles/M0r-clip-crop-failed-parity-1e-3`에 남겼다.
  - 기준을 0.005로 바꾼 이유는 `tools/export/clip_comparison_onnx.py`의 주석에 적었다.
- 카메라 화면 서비스(`hw/live_view.py`)에서 M6과 M0r을 고를 수 있다. Nano 측정을 통과한 번들만 목록에 나온다.

## M0r · 우리 코드로 재현한 M0

- 목적: 대필의 레시피를 우리 코드로 재현한다. M5와 M6은 이 실행과 한 가지씩 다르다.
- 분류기: MobileCLIP-S0 이미지 인코더
- 학습 전 가설: 우리 코드가 대필의 M0 레시피를 재현한다.
- 결과: M0과 같은 오탐 0%와 P1 경보 클립 2/4를 냈다. P1 재현율은 45%로 M0의 55%보다 낮았다.
- 과적합 판정: 과적합이다. 마지막 단계에서 validation loss가 14% 올랐다.
- τ는 0.00125다. 이 τ를 실제 프레임에 쓰면 N1의 거의 모든 프레임이 오탐이 된다.

<!-- RESULTS:M0r -->
공통 기준 결과 (M0r)

| 항목 | 값 |
|---|---|
| 기준 이름 | M0r-yoloe-mobileclip-reproduced |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.997 / 0.0% / 99.3% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 45.0% [33.1–57.5] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.895 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 0 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 79.2% / 82.7% |
| τ (합성 validation FPR 5%) | 0.00125 |
| τ에서 N1 FPR / P1 Recall | 100.0% / 100.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.0124 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 0.0% / 25.9% · 13.8% |
| τ_NV에서 P1 Recall · 경보 클립 | 86.7% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 100.0% / 100.0% |
| 합성 test FPR / Recall @ τ 합성 | 4.5% / 100.0% |
| 합성 test FPR / Recall @ τ_NV | 1.2% / 100.0% |
| 파라미터 (검출기 포함) | 14.11M |
| ONNX 파일 크기 (검출기 포함) | 57 MB |
| Nano 프레임당 지연 p50 / p95 | 1114 / 1284 ms |
| Nano 검출 / 분류 p50 | 568 / 540 ms |
| Nano 처리량 | 0.88장/초 |
| Nano 프로세스 최대 RSS | 427 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 2067 MB |
| Nano CPU 최고 온도 | 36.5 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.36 / 1.31 W |
| Nano 프레임당 에너지 | 6.09 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## M5 · crop 없이 학습한 MobileCLIP-S0

- 목적: YOLOE crop의 효과를 확인한다. 슬라이드 12는 안경만 잘라 분류하는 방식을 제시했다.
- 바꾼 점: 2단계와 3단계도 전체 화면으로 학습하고, 추론도 전체 화면으로 한다.
- 학습 전 가설: crop이 없으면 같은 FPR에서 재현율이 떨어진다.
- 결과: 가설대로 P1 재현율이 18.3%로 떨어졌다. P1 경보 클립은 0/4였다.
- 해석: 슬라이드 12의 주장과 맞는다.
- 과적합 판정: 적합이다.

<!-- RESULTS:M5 -->
공통 기준 결과 (M5)

| 항목 | 값 |
|---|---|
| 기준 이름 | M5-mobileclip-full-image |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.995 / 0.5% / 99.6% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 18.3% [10.6–29.9] · 경보 클립 0/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.728 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 0 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 40.0% / 41.2% |
| τ (합성 validation FPR 5%) | 0.000965 |
| τ에서 N1 FPR / P1 Recall | 100.0% / 100.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.00781 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 0.0% / 97.6% · 96.5% |
| τ_NV에서 P1 Recall · 경보 클립 | 71.7% · 3/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 84.8% / 84.5% |
| 합성 test FPR / Recall @ τ 합성 | 4.3% / 100.0% |
| 합성 test FPR / Recall @ τ_NV | 1.6% / 100.0% |
| 파라미터 (검출기 포함) | pending |
| ONNX 파일 크기 (검출기 포함) | pending |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## M6 · YOLOE crop + CLIP ViT-B/32

- 목적: 슬라이드 30은 MobileCLIP-S0를 CLIP보다 빠른 분류기로 골랐다. M6은 그 선택을 확인한다.
- 바꾼 점: 분류기만 OpenAI CLIP ViT-B/32(`openai/clip-vit-base-patch32`)로 바꿨다.
- 학습 전 가설: Nano에서 더 느리고, 정확도는 분명하게 높지 않다.
- 결과: 가설과 달리 정확도가 분명하게 높았다.
  - 실제 P1 재현율 90%, P1 경보 클립 4/4
  - N1 오탐 1.5%, N1 경보 1회
  - 처음 보는 사람의 생성 영상 재현율 90.7%
- 0.5에서 슬라이드 44의 목표(FPR 5% 이하, 재현율 90% 이상)를 함께 맞춘 모델은 M6뿐이다.
- 과적합 판정: 미수렴이다. 마지막 train macro-F1이 0.959였다. 더 학습하면 달라질 수 있다.
- 합성 test는 다른 모델보다 낮다(macro-F1 0.965, FPR 5.1%). 실제 영상에서는 반대였다.
- 약점: 김찬영의 Meizu 생성 영상에서 프레임 재현율이 44%였다.
- 가중치: 5070ti `runs/model-comparison-M6-20261203/checkpoint.pt` (350MB, sha256 `7ac1f693…`)
- Nano 번들: 5070ti `nano-bench-20261204/bundles/M6-clip-crop`, Nano `~/camera-glasses/nano-m6-clip-b32`

<!-- RESULTS:M6 -->
공통 기준 결과 (M6)

| 항목 | 값 |
|---|---|
| 기준 이름 | M6-yoloe-clip-b32 |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.965 / 5.1% / 98.0% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 3.8% [1.5–9.4] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 1.5% [0.9–2.5] · 경보 1회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 90.0% [79.9–95.3] · 경보 클립 4/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.911 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 0 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 100.0% / 90.7% |
| τ (합성 validation FPR 5%) | 0.746 |
| τ에서 N1 FPR / P1 Recall | 0.4% / 81.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 42.2% [39.2–45.3] · 23회 · 27.3% |
| τ_NV (NV FPR 5%) | 0.891 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 0.0% / 0.0% · 0.0% |
| τ_NV에서 P1 Recall · 경보 클립 | 75.0% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 100.0% / 48.2% |
| 합성 test FPR / Recall @ τ 합성 | 2.8% / 95.2% |
| 합성 test FPR / Recall @ τ_NV | 1.3% / 88.7% |
| 파라미터 (검출기 포함) | 90.55M |
| ONNX 파일 크기 (검출기 포함) | 363 MB |
| Nano 프레임당 지연 p50 / p95 | 949 / 1264 ms |
| Nano 검출 / 분류 p50 | 568 / 374 ms |
| Nano 처리량 | 1.03장/초 |
| Nano 프로세스 최대 RSS | 900 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 2187 MB |
| Nano CPU 최고 온도 | 37.0 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.60 / 1.54 W |
| Nano 프레임당 에너지 | 5.45 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## M6z · 학습하지 않은 CLIP ViT-B/32

- 목적: M6의 성능이 학습에서 왔는지 확인한다.
- 바꾼 점: 학습 단계를 모두 건너뛰었다. 프롬프트만으로 분류한다.
- 결과: 실제 AUROC가 0.431로 우연보다 낮았다. N1에서 경보가 20회 울렸다.
- 해석: M6의 성능은 학습에서 나왔다.

<!-- RESULTS:M6z -->
공통 기준 결과 (M6z)

| 항목 | 값 |
|---|---|
| 기준 이름 | M6z-yoloe-clip-b32-zero-shot |
| 합성 test macro-F1 / FPR / Recall (0.5) | 0.625 / 3.9% / 35.7% |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 39.6% [36.6–42.6] · 경보 20회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 38.3% [27.1–51.0] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.431 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 0 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 20.0% / 22.6% |
| τ (합성 validation FPR 5%) | 0.547 |
| τ에서 N1 FPR / P1 Recall | 15.4% / 26.7% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.381 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 1.0% / 98.6% · 97.9% |
| τ_NV에서 P1 Recall · 경보 클립 | 61.7% · 2/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 41.6% / 33.2% |
| 합성 test FPR / Recall @ τ 합성 | 1.7% / 29.2% |
| 합성 test FPR / Recall @ τ_NV | 18.1% / 54.5% |
| 파라미터 (검출기 포함) | pending |
| ONNX 파일 크기 (검출기 포함) | pending |
| Nano 측정 | 측정 안 함 (실제 성능이 낮아 후보에서 뺌) |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

## 알려진 문제

- 1,000장 표본이 대필과 다르다. 그래서 M0r과 M0은 같은 모델이 아니다.
- τ는 합성 validation에서 정했다. M0r과 M5의 τ는 0.001 근처라서 실제 영상에서는 쓸 수 없다.
- seed는 42 하나뿐이다. seed에 따른 차이는 측정하지 않았다.
- 실제 카메라 안경은 클립 4개의 60장뿐이다.
