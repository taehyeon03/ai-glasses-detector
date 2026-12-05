# 카메라 부위를 직접 찾는 모델

## 원래 발표에서 이번 실험까지

기준 자료는 `AI임베디드시스템 중간발표 1조 ppt.pptx`다.

- 출발점이 된 슬라이드와 원래 방법: 12쪽은 작은 외형 차이를 확대해서 보는 문제를 다뤘다. 47쪽과 48쪽은 DINO와 입력 영역을 비교했다.
- 원래 방법으로 해결하려던 문제: 일반 안경과 카메라 안경의 작은 외형 차이를 구별하는 것이다.
- 이후 실험에서 확인한 한계: 기존 모델은 이미지 라벨(0/1)만으로 학습했다. 그래서 모델이 카메라를 보고 판정하는지 확인할 수 없었다.
  - [camera_lens_evidence](../camera_lens_evidence/README.md)에서 후보를 지운 효과는 사전 기준을 통과하지 못했다.
  - 한 사진에서는 표시한 후보가 입력 밖에 있었는데도 카메라 안경으로 판정했다.
  - M2(DETR)와 M4(YOLO)의 박스는 YuNet이 자동으로 찾은 안경 영역이다. 카메라 영역이 아니다.
- 이번에 바꾼 이유: 카메라 부위의 위치를 직접 학습하면 모델이 카메라를 찾는지 박스로 검증할 수 있다.
- 원래 발표 이후에 새로 추가한 내용: zero-shot transformer 탐지기로 후보 박스를 만들고 검토한 뒤 탐지기를 학습한다.

기존 접근 → 확인한 문제 → 변경한 이유 → 비교 실험 → 결과 → 다음 질문의 순서로 기록한다.

## 확인하려는 문제

사람이 확인한 카메라 박스가 학습 데이터에 없다.
`mobile-views-v1/metadata.json`의 `exact_camera_annotations`는 pending이다.
기존 사람 주석 39장은 유튜브 영상의 프레임이다.
그 영상들은 승인 목록에서 `not_confirmed`다.
그래서 그 39장은 이번 평가와 부위 분석에 쓰지 않는다.

## 가설

실행 전에 세운 가설이다.

1. OWLv2나 Grounding DINO는 학습 없이도 상위 3개 박스 중 하나를 대부분의 이미지에서 카메라 개구부에 놓는다.
2. 그렇다면 사람은 박스를 확인하거나 고치기만 하면 된다.
3. 확인한 박스로 학습한 탐지기는 카메라 부위를 찾는다. 그 부위의 점수로 판정하면 제품을 외우는 대신 카메라를 보게 된다.

## 단계

1. 후보 생성: train의 카메라 안경 이미지에서 제품마다 4장(15개 제품, 60장)을 고른다. 두 탐지기의 상위 박스를 기록한다.
2. 후보 검토: 사람이 overlay를 보고 맞은 박스를 고른다.
   - 사람이 검토하기 어려우면, 사용자가 지시한 대로 Claude가 검토하고 라벨을 붙인다.
   - Claude의 판단은 `reviewer: claude`로 기록한다. 사람이 확인한 정답으로 기록하지 않는다.
3. 후보가 약하면: Claude가 직접 박스를 그린다. 같은 이미지에서 두 방법을 비교한다.
4. 탐지기 학습: 검토한 박스로 카메라 부위 탐지기를 학습한다. 판정 성능은 공통 기준(evaluation_standard.md)으로 잰다.

## 비교 조건

- 데이터: KTH03/camera-glasses-research-20261127, revision 0d8cef1decdbd80bcce5aacd6f36a093c71af3cc
- 분할: 기존 분할과 같다. 같은 제품이 여러 분할에 있다. 그래서 처음 보는 제품의 성능으로 해석하지 않는다.
- 관심 영역은 train에서만 정한다.
- 설정: [camera_part_proposals.json](../../configs/experiments/camera_part_proposals.json)
- seed 42

## 실행과 기록

- 실행 명령: `python -m tools.annotation.propose_camera_parts --config configs/experiments/camera_part_proposals.json --out runs/camera-part-proposals-20261205`
- 비공개 산출물: 5070ti `/mnt/data/ai-glasses-research/runs/camera-part-proposals-20261205` (얼굴 이미지가 있으므로 공개하지 않는다)
- Jetson Nano 검증: pending

## 결과와 해석

pending
