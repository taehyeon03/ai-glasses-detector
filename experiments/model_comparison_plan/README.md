# 모델 비교 계획과 평가 기준표에 따른 비교

기준 문서는 팀이 2026-12-03에 공유한 `모델비교_실험계획_평가기준표.pdf`이다.

## 원래 발표에서 이번 실험까지

- 출발점이 된 슬라이드와 원래 방법: 슬라이드 16, 33, 38은 YOLOE 검출과 MobileCLIP-S0 분류의 2단계 구조를 제안했다. 이 구조가 M0이다.
- 슬라이드 15는 닫힌 클래스의 일반 YOLO를 한계로 들었다. M4는 이 주장을 실제로 확인한다.
- 슬라이드 30은 MobileCLIP-S0를 ViT-B/16 CLIP보다 빠른 분류기로 선택했다. M6은 이 선택을 확인한다.
- 슬라이드 12는 안경만 잘라 분류하는 방식을 제시했다. M5는 crop 없이 같은 분류기를 학습해서 crop의 효과를 확인한다.
- 슬라이드 44는 FPR 5% 이하와 Recall 90% 이상을 목표로 정했다.
- 슬라이드 35는 검사 1회 1초 이내를 목표로 정했다.
- 원래 발표 이후에 새로 추가한 내용: M1(MobileNet), M2(DETR), M3(DINOv2)는 발표 이후에 추가한 비교 모델이다.

## 확인하려는 문제

음성(일반 안경)만으로 모델을 고르면 모든 입력을 일반 안경으로 판정하는 모델도 0%가 된다.
그래서 모든 모델의 Recall과 Nano 지연과 메모리를 같은 기준으로 잰다.

## 가설

설정 파일마다 실행 전 가설을 적었다.
- M0r: 우리 코드가 대필의 M0 레시피를 재현한다. 이 실행이 M5와 M6의 기준이다.
- M4: YOLO11n 하나로도 같은 validation FPR에서 M0의 Recall에 도달하고, Nano 지연은 더 짧다.
- M5: YOLOE crop이 없으면 같은 FPR에서 Recall이 떨어진다.
- M6: CLIP ViT-B/32는 Nano에서 더 느리고, 정확도는 분명하게 높지 않다.

## 비교 조건

- 한 번에 한 가지만 바꾼다.
- 구조: M0 vs M1, M4, M5
- 분류기: M0 vs M6 (YOLOE crop 고정)
- 검출기: M0 vs M8 (선택, 미실행)
- M0 레시피(대필 증거 묶음에서 확인): 전체 이미지 7,000장으로 lr 3e-5, 1 epoch 학습한다. 이어서 YOLOE crop 흔들기로 1,000장, lr 1e-5, 1 epoch 학습한다. 마지막으로 흔들기와 motion blur로 같은 1,000장을 lr 1e-5, 1 epoch 학습한다.
- 우리 1,000장 표본은 같은 규칙(클래스별 500장, random.Random(42))을 쓴다. 행 순서가 달라서 대필의 1,000장과 같지 않다.
- M4의 박스는 사람이 그린 정답이 아니다. DETR과 같은 YuNet 자동 ROI이다.
- 데이터: `KTH03/camera-glasses-research-20261127` revision `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`, 인물 그룹 단위 7 : 1.5 : 1.5 분할
- τ@FPR5%: 합성 validation 1,500장에서 FPR이 5% 이하가 되는 가장 낮은 τ를 고른다. 테스트 세트로 τ를 고르지 않는다.
- 경보 규칙: 최근 10장 중 7장 이상이 0.5 이상이면 경보이다. 계획서의 예시(10장 중 6장)가 아니라 현재 배포한 규칙을 쓴다.
- 테스트 세트: P1 카메라 안경 클립 4개와 N0 일반 안경 클립 7개(11개 검증 클립)와 N1 Nano 실시간 일반 안경 998프레임
- 설정 파일: `configs/experiments/model_comparison_{M0r,M4,M5,M6,M6_zero_shot}.json`

## 실행과 기록

- 프레임 로그: `python -m tools.evaluation.score_comparison_frames --model <ID> --runtime <nano|daepil|clip|yolo> --bundle <경로> --input validation:<view_cache> --input clips:<clips11> --input frames:<폴더>:<times.json>:0:N1 --device pc-5070ti-cpu --out <ID>.csv`
- 요약표: `python -m tools.reporting.model_comparison_report --logs <frame-logs> --out <폴더> [--nano nano.json]`
- 학습: `camera_glasses.training.clip_view_comparison`(M0r, M5, M6), `camera_glasses.training.single_stage_yolo`(M4)
- 비공개 산출물의 위치: 5070ti `/mnt/data/ai-glasses-research/model-comparison-20261203/`와 `runs/model-comparison-*`
- PC에서 잰 지연은 `device=pc-5070ti-cpu`로 표시한다. Nano 지연으로 해석하지 않는다.

## 결과와 해석

요약표는 계획서 6-③의 열을 쓴다.
두 열을 더했다.
- "N1 실시간 FPR@0.5"는 Nano 실시간 일반 안경 998프레임만의 FPR이다.
- "τ에서 실제 FPR"은 합성 validation에서 정한 τ를 실제 일반 안경 프레임에 적용한 FPR이다.

전체 표: 5070ti `/mnt/data/ai-glasses-research/model-comparison-20261203/report-20261204-final/model-comparison.md`
Nano 지연과 메모리와 TRT 열은 모두 pending이다.
아래 지연은 측정하지 않았다. PC 지연은 Nano 지연으로 해석하지 않는다.

| 모델 | FPR@0.5 | N1 FPR@0.5 | Recall@0.5 | Recall@FPR5% (τ) | τ에서 실제 FPR | AUROC | 오경보/분 | 클립 탐지 | 검출 실패 |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| M0 대필 | 0.0% | 0.0% | 55.0% | 100.0% (τ=0.000707) | 90.8% | 0.884 | 0 | 2/4 | 1.9% |
| M0r 우리 재현 | 0.0% | 0.0% | 45.0% | 100.0% (τ=0.00125) | 90.8% | 0.895 | 0 | 2/4 | 1.9% |
| M1 MobileNet | 0.1% | 0.1% | 45.0% | 76.7% (τ=0.00912) | 81.7% | 0.872 | 0 | 2/4 | 2.6% |
| M2 DETR | 15.9% | 16.0% | 80.0% | 46.7% (τ=0.82) | 0.3% | 0.983 | 1.9 | 4/4 | 2.6% |
| M3 DINOv2 | 56.5% | 62.2% | 71.7% | 80.0% (τ=0.135) | 75.2% | 0.808 | 10.9 | 4/4 | 2.6% |
| M4 YOLO11n (retry4) | 0.3% | 0.3% | 80.0% | 95.0% (τ=0.0209) | 16.9% | 0.978 | 0 | 4/4 | 23.0% |
| M5 crop 없음 | 0.0% | 0.0% | 18.3% | 100.0% (τ=0.000965) | 90.6% | 0.728 | 0 | 0/4 | 0.0% |
| M6 CLIP B/32 학습 | 1.7% | 1.5% | 90.0% | 81.7% (τ=0.746) | 0.4% | 0.911 | 0.272 | 4/4 | 1.9% |
| M6z CLIP B/32 zero-shot | 35.8% | 39.6% | 38.3% | 26.7% (τ=0.547) | 14.0% | 0.431 | 5.43 | 2/4 | 1.9% |

M4의 기록:
- retry1은 저장소 밖에서 `git rev-parse`가 실패했다.
- retry2는 30 epoch를 학습했다. Ultralytics가 마지막에 콜백을 한 번 더 불러서 epoch 기록이 31개가 되었다. 그래서 `validate_run`에서 실패했다.
- retry3은 `checkpoint.pt`와 혼동행렬 그림이 없어서 `validate_run`에서 실패했다.
- retry4는 두 문제를 고친 코드로 다시 학습했다. `validate_run` 결과는 valid였다.
- retry4의 프레임 로그는 `M4r4-yolo11n-single-stage-retry4.csv`이다.
- retry2와 retry4의 프레임 점수 2,663개는 모두 같았다(최대 차이 0.0). 학습은 `deterministic=True`와 seed 42로 실행했다.
- 체크포인트와 ONNX 파일의 해시는 실행마다 달랐다. 파일의 메타데이터가 달라서 생긴 차이로 본다. 이 원인은 따로 확인하지 않았다.
- 최종 요약표: 5070ti `model-comparison-20261203/report-20261204-final/model-comparison.md`
- 실패한 실행은 모두 `runs/`에 그대로 남겼다.

가설별 결과:
- M0r: M0과 같은 오탐 0%와 클립 2/4를 냈다. Recall은 45.0%로 M0의 55.0%보다 낮았다. 1,000장 표본의 순서가 달라서 같은 모델은 아니다.
- M4: 가설대로 YOLO11n 하나로 M0보다 높은 Recall(80.0%)을 냈다. 대신 검출 실패가 23.0%였다. 신뢰도가 낮은 박스를 판정에서 뺐기 때문이다. Nano 지연은 pending이다.
- M5: 가설대로 crop 없이 학습하자 Recall이 18.3%로 떨어졌다. 클립 탐지는 0/4였다. 슬라이드 12의 주장과 맞는다.
- M6: 가설과 달리 정확도가 분명하게 높았다. 실제 Recall 90.0%와 클립 4/4를 냈다. 실시간 오탐은 1.5%였다. Nano 지연은 pending이다.
- M6z: 학습하지 않은 CLIP은 AUROC 0.431로 우연보다 낮았다.

τ@FPR5%에 대한 관측:
- 합성 validation에서 정한 τ를 실제 프레임에 쓰면 대부분 모델의 FPR이 29–91%가 되었다.
- 예외는 M2(0.3%), M6(0.4%), Y2(0.0%), C2(0.3%)였다.
- 그래서 계획서의 "Recall@FPR5%" 열은 실제 영상에서의 운영점을 나타내지 못한다.

과적합 판정(`tools.reporting.training_diagnostics`, 5070ti `training-diagnostics-20261204/`):
- M0r: 과적합 (마지막 단계에서 validation loss 14% 상승)
- M5: 적합
- M6: 미수렴 (마지막 train macro-F1 0.959)
- M6z: 학습하지 않은 평가라 판정에 의미가 없다.
- M4 retry4: 과적합과 미수렴. validation loss가 22 epoch 뒤에 45% 올랐다. 마지막 7 epoch에서는 다시 77% 내려갔다. 곡선이 크게 흔들려서 두 규칙에 모두 걸렸다.

## 다음 실험으로 이어지는 질문

- M6은 실제 영상에서 가장 균형이 좋았다. Nano에서 B/32의 지연이 슬라이드 35의 1초 목표 안에 드는가?
- M4는 Recall이 높지만 프레임의 23%를 판정하지 못했다. 신뢰도 기준을 낮추면 오탐이 얼마나 늘어나는가? 이 기준은 실제 검증 세트에서 정해야 한다.
- 합성 validation에서 정한 τ는 실제 영상에 옮겨지지 않았다. 실제 영상으로 된 별도의 검증 세트를 촬영해야 한다.
- 슬라이드 44의 목표(FPR 5% 이하, Recall 90% 이상)를 0.5에서 함께 맞춘 모델은 M6뿐이다. 카메라 안경 표본은 4개 클립뿐이라서 이 판단은 아직 약하다.

## 실제 환경에서의 평가

- 실제 착용한 카메라 안경(P1 실촬영): pending
- N2 웨이페어러 닮은꼴과 N3 미착용과 조건별 클립: pending (촬영 필요)
- Jetson Nano 4GB 단계별 지연과 메모리(tegrastats): pending
- TensorRT 변환 여부: pending
- 30분 동안 동작한 결과: pending
