# 대필이 최고 모델 · YOLOE-26n + MobileCLIP-S0 (블러 증강) + 2단계 경고

> 실험자: 대필이 (`abscbn11112` 계정). 2026-12-03 기준 대필이가 공유한 실험 중 최종 모델입니다.

## 왜 이 모델인가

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

## 구성

| 단계 | 내용 |
| --- | --- |
| 안경 위치 | YOLOE-26n-seg, `eyeglasses` 프롬프트, 입력 640, 신뢰도 0.15, 긴 변 ×1.2 정사각형 crop |
| 분류 | MobileCLIP-S0 이미지 인코더 파인튜닝 (텍스트 인코더 고정), 카메라 점수 0.50 기준 |
| 시간 판정 | `pipeline/two_stage_warning.py`의 `TwoStageWarning` (의심 → 겹치지 않는 구간에서 경고) |

## 이 폴더의 파일

| 파일 | 내용 |
| --- | --- |
| [model-runtime.md](model-runtime.md) · [PDF](model-runtime.pdf) | 모델 구조와 동작 설명 (발표용) |
| [experiment-log.md](experiment-log.md) | 전처리 비교, 증강 조건, 혼동행렬 등 전체 실험 기록 |
| [scores.json](scores.json) | 실촬영 영상별 프레임 점수 (2단계 판정 재생용) |

## 재현

```bash
python -m scripts.replay_two_stage_warning models/daepil_yoloe_mobileclip/scores.json replay.json
python -m unittest tests.test_two_stage_warning
```

## 가중치 위치

[Google Drive 공유 폴더](https://drive.google.com/drive/folders/1c_cDM195-sRvp_saK3hEcW9QgygUcoVI)에서 [camera-glasses-trained-weights.zip](https://drive.google.com/file/d/1XkIcNKHNpzTVtjQfkEV2dsDVcjrEgtll/view?usp=drivesdk)을 받습니다. [3초 테스트 클립 11개](https://drive.google.com/drive/folders/1zuAj-Idos7CGhfl4NWtQXV_pLGu1vj-G)와 [클립 전체 ZIP](https://drive.google.com/file/d/1506RSvhnKDueQhDtNWA4BRLq_cSBLMZW/view?usp=drivesdk)도 같은 폴더에 있습니다. 링크가 있는 사람은 보기와 다운로드가 가능합니다.
클립은 일반 안경 7개와 카메라 안경 4개입니다. 기존 원본 영상에서 추출한 별도 비교 입력이므로 위의 원본 영상 성능과 구분합니다.
최종 체크포인트는 `mobileclip_s0_camera_glasses_motion_blur.pt` (SHA-256 `950a6d5a55987f89bdf66484e12a71dbe7e97e1feced985304be50c35564d0e4`)입니다.
설치와 점검 방법은 [모델별 가중치와 실행 안내](../../docs/guides/model_handoff.md#대필--yoloe와-mobileclip)에 있습니다.
기반 가중치는 [MobileCLIP-S0](https://huggingface.co/apple/MobileCLIP-S0)와 Ultralytics YOLOE-26n-seg입니다.
학습 데이터 리비전: `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`.

## 이전 단계 기록

- [전체 사진 제로샷](../../docs/experiments/mobileclip-zero-shot.md)
- [YOLOE 영역 제로샷](../../docs/experiments/yoloe-mobileclip-crops.md)
- [MobileCLIP 파인튜닝 파일럿](../../docs/experiments/mobileclip-finetune-pilot.md)
- [팀 공유 결과 (2026-11-28)](../../docs/experiments/results/mobileclip-20261128/validation-summary.json)
