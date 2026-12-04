# 대필 · YOLOE-26n + MobileCLIP-S0 (모델 비교의 M0)

> **이 문서를 읽는 규칙**
> - 문서는 `<!-- SECTION:COMMON -->` 표시가 있는 "공통 기준" 부분과 `<!-- SECTION:LEGACY -->` 표시가 있는 "과거 기록" 부분으로 나뉜다.
> - 다른 모델과 비교할 때는 "공통 기준" 부분의 숫자만 쓴다.
> - "과거 기록" 부분의 숫자는 다른 평가 자료나 다른 판정 규칙으로 낸 값이다. 이 숫자를 다른 모델의 숫자와 비교하지 않는다.
> - "과거 기록" 부분의 숫자를 지금의 성능으로 인용하지 않는다.
> - 공통 기준은 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)에 있다.

<!-- SECTION:COMMON -->
## 공통 기준으로 다시 채점한 결과 (모델 비교의 M0)

이 절은 2026-12-04에 추가했다.
아래 "과거 기록"의 숫자는 대필이 고른 11개 영상과 2단계 경고로 낸 결과다.
아래 숫자는 [공통 평가 기준](../../experiments/model_comparison_plan/evaluation_standard.md)으로 다시 채점한 결과다.

- 번들: `nano-daepil` (`yoloe-26n-seg.onnx`, `mobileclip-trained.onnx`)
- 체크포인트 sha256: `950a6d5a…` (아래 "과거 기록"의 최종 체크포인트와 같다)
- 실행 코드: `hw/daepil_runtime.py` (ONNX Runtime CPU)
- 전처리: YOLOE 상자의 긴 변을 1.2배로 넓힌 정사각형을 자른다. 짧은 변 256으로 줄이고 가운데 256×256을 쓴다.
- 상자가 없으면 전체 화면으로 계산한다.
- 2단계 경고 대신 공통 규칙(최근 10장 중 7장)으로 경보를 셌다.
- 같은 레시피를 우리 코드로 재현한 모델은 M0r이다. [M0r 설명](../taehyeon_yoloe_clip_classifiers/README.md)에 있다.

<!-- RESULTS:M0 -->
공통 기준 결과 (M0)

| 항목 | 값 |
|---|---|
| 기준 이름 | M0-yoloe-mobileclip |
| 합성 test macro-F1 / FPR / Recall (0.5) | pending |
| 실제 일반 안경 N0 FPR@0.5 (105장) [95% 구간] | 0.0% [0.0–3.5] |
| Nano 실시간 일반 안경 N1 FPR@0.5 (998장) [95% 구간] | 0.0% [0.0–0.4] · 경보 0회 |
| 실제 카메라 안경 P1 Recall@0.5 (60장) [95% 구간] | 55.0% [42.5–66.9] · 경보 클립 2/4 |
| 실제 AUROC (P1 대 N0+N1) | 0.884 |
| 점수 없는 프레임 (N0+N1+P1 1,163장) | 0 |
| 생성 영상 Recall@0.5 (김태현 / 처음 보는 사람) | 76.0% / 56.2% |
| τ (합성 validation FPR 5%) | 0.000707 |
| τ에서 N1 FPR / P1 Recall | 99.9% / 100.0% |
| NV 일반 안경 검증 FPR@0.5 (1,000장) [95% 구간] · 경보 · 경보 시간 | 0.0% [0.0–0.4] · 0회 · 0.0% |
| τ_NV (NV FPR 5%) | 0.00283 |
| τ_NV에서 N0 FPR / N1 FPR · 경보 시간 | 2.9% / 12.6% · 2.0% |
| τ_NV에서 P1 Recall · 경보 클립 | 85.0% · 4/4 |
| τ_NV에서 생성 영상 Recall (김태현 / 처음 보는 사람) | 100.0% / 90.3% |
| 합성 test FPR / Recall (τ 합성 · τ_NV) | pending |
| 파라미터 (검출기 포함) | 14.06M |
| ONNX 파일 크기 (검출기 포함) | 57 MB |
| Nano 프레임당 지연 p50 / p95 | 1082 / 1415 ms |
| Nano 검출 / 분류 p50 | 570 / 507 ms |
| Nano 처리량 | 0.90장/초 |
| Nano 프로세스 최대 RSS | 426 MB |
| Nano 보드 RAM 최대 (서비스 정지) | 2064 MB |
| Nano CPU 최고 온도 | 35.0 °C |
| Nano 평균 전력 (측정 중 / 대기) | 5.33 / 1.29 W |
| Nano 프레임당 에너지 | 5.92 J |
| Nano 실행 ID | nano-pipeline-benchmark-20261204-retry1 |

구간은 프레임을 서로 독립으로 본 95% Wilson 구간이다.
같은 클립의 프레임은 서로 닮았으므로 실제 불확실성은 이 구간보다 크다.
<!-- /RESULTS -->

- 오탐은 N0와 N1 모두 0%다.
- 실제 카메라 안경 재현율은 55%다. P1 클립 4개 중 2개에서 경보가 울렸다.
- τ(0.0007)를 실제 프레임에 쓰면 N1의 99.9%가 오탐이 된다.

<!-- SECTION:LEGACY -->
## 과거 기록 (공통 기준 이전 · 다른 모델과 비교하지 않는다)

이 부분은 2026-12-04 이전의 기록이다.
여기의 숫자는 공통 기준과 다른 평가 자료나 판정 규칙으로 냈다.
어떤 기준이 달랐는지는 [evaluation_standard.md](../../experiments/model_comparison_plan/evaluation_standard.md)의 2절에 있다.
실행 ID와 해시와 명령은 기록 그대로 둔다.

과거 기록의 대표 모델 설명은 대필이 2026-12-03에 정리한 내용이다. 그때 쓴 "최고 모델"은 대필의 실험 안에서 고른 모델이라는 뜻이다.

> 실험자: 대필이 (`abscbn11112` 계정). 2026-12-03 기준 대필이가 공유한 실험 중 최종 모델입니다.

### 왜 이 모델인가

대필이의 MobileCLIP 실험은 제로샷 → YOLOE 영역 제로샷 → 전체 사진 파인튜닝 → 자르기 증강 → 블러 증강 + 2단계 경고 순서로 진행됐습니다.
마지막 단계인 **블러 증강 추가 학습** 모델이 흐린 입력까지 포함해 가장 균형이 좋아서 이 폴더의 대표 모델로 골랐습니다.

| 합성 검증 1,500장 | 정확도 (선명) | 정확도 (흐림) |
| --- | ---: | ---: |
| 자르기 증강 모델 B | 99.93% | 86.67% |
| 블러 없는 추가 학습 | 100.00% | 86.00% |
| **블러 증강 추가 학습 (대표)** | 99.13% | **99.40%** |

실촬영 11개 영상 (일반 7 · 카메라 4, 초당 2장)의 2단계 경고 결과:

| 조건 | 혼동행렬 [일반] / [카메라] | Macro-F1 | 오경보 |
| --- | --- | ---: | ---: |
| 원본 · 2단계 경고 | [7, 0] / [0, 4] | 100.0% | 0/7 |
| 흐림 · 2단계 경고 | [7, 0] / [1, 3] | 89.5% | 0/7 |

표본이 11개라 작고, 같은 제품이 학습·검증에 함께 들어 있습니다.
김태현 방식과 같은 YouTube 72구간으로는 아직 평가하지 않았습니다 ([비교 문서](../../docs/approach-comparison.md)).

### 구성

| 단계 | 내용 |
| --- | --- |
| 안경 위치 | YOLOE-26n-seg, `eyeglasses` 프롬프트, 입력 640, 신뢰도 0.15, 긴 변 ×1.2 정사각형 crop |
| 분류 | MobileCLIP-S0 이미지 인코더 파인튜닝 (텍스트 인코더 고정), 카메라 점수 0.50 기준 |
| 시간 판정 | `pipeline/two_stage_warning.py`의 `TwoStageWarning` (의심 → 겹치지 않는 구간에서 경고) |

### 이 폴더의 파일

| 파일 | 내용 |
| --- | --- |
| [model-runtime.md](model-runtime.md) · [PDF](model-runtime.pdf) | 모델 구조와 동작 설명 (발표용) |
| [experiment-log.md](experiment-log.md) | 전처리 비교, 증강 조건, 혼동행렬 등 전체 실험 기록 |
| [scores.json](scores.json) | 실촬영 영상별 프레임 점수 (2단계 판정 재생용) |

### 재현

```bash
python -m scripts.replay_two_stage_warning models/daepil_yoloe_mobileclip/scores.json replay.json
python -m unittest tests.test_two_stage_warning
```

### 가중치 위치

[Google Drive 공유 폴더](https://drive.google.com/drive/folders/1c_cDM195-sRvp_saK3hEcW9QgygUcoVI)에서 [camera-glasses-trained-weights.zip](https://drive.google.com/file/d/1XkIcNKHNpzTVtjQfkEV2dsDVcjrEgtll/view?usp=drivesdk)을 받습니다. [3초 테스트 클립 11개](https://drive.google.com/drive/folders/1zuAj-Idos7CGhfl4NWtQXV_pLGu1vj-G)와 [클립 전체 ZIP](https://drive.google.com/file/d/1506RSvhnKDueQhDtNWA4BRLq_cSBLMZW/view?usp=drivesdk)도 같은 폴더에 있습니다. 링크가 있는 사람은 보기와 다운로드가 가능합니다.
클립은 일반 안경 7개와 카메라 안경 4개입니다. 기존 원본 영상에서 추출한 별도 비교 입력이므로 위의 원본 영상 성능과 구분합니다.
최종 체크포인트는 `mobileclip_s0_camera_glasses_motion_blur.pt` (SHA-256 `950a6d5a55987f89bdf66484e12a71dbe7e97e1feced985304be50c35564d0e4`)입니다.
설치와 점검 방법은 [모델별 가중치와 실행 안내](../../docs/guides/model_handoff.md#대필--yoloe와-mobileclip)에 있습니다.
기반 가중치는 [MobileCLIP-S0](https://huggingface.co/apple/MobileCLIP-S0)와 Ultralytics YOLOE-26n-seg입니다.
학습 데이터 리비전: `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`.

### 이전 단계 기록

- [전체 사진 제로샷](../../docs/experiments/mobileclip-zero-shot.md)
- [YOLOE 영역 제로샷](../../docs/experiments/yoloe-mobileclip-crops.md)
- [MobileCLIP 파인튜닝 파일럿](../../docs/experiments/mobileclip-finetune-pilot.md)
- [팀 공유 결과 (2026-11-28)](../../docs/experiments/results/mobileclip-20261128/validation-summary.json)
