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

## 진행 기록 (2026-12-05)

### 1. zero-shot 후보 (train 카메라 안경 60장, 제품마다 4장)

- 실행: `runs/camera-part-proposals-20261205`는 transformers 5의 함수 이름 때문에 실패했다. 실패 기록은 지우지 않았다.
- 재실행: `runs/camera-part-proposals-20261205-retry1`
- OWLv2와 Grounding DINO가 함께 가리킨 작은 박스만 남겼다(IoU ≥ 0.3, 폭 ≤ crop의 8%).
- Claude가 review sheet를 보고 판단했다. 사람이 확인한 정답이 아니다.
  - 60장 중 58장에 카메라나 표시등을 덮는 박스가 하나 이상 있었다.
  - 박스 135개 중 88개(65%)가 카메라나 표시등이었다.
  - 틀린 박스는 주로 코받침, 다리 블록, 로고, 렌즈 영역이었다.
  - 기록: [claude-audit-agreement-20261205.json](results/claude-audit-agreement-20261205.json)
- CLIP으로 부위를 다시 분류해서 걸렀다. 틀린 박스는 줄었지만 가운데 카메라도 일부 버려졌다.

### 2. 안경 구조 조건 (사용자 제안)

- 사용자의 제안: 카메라 안경의 렌즈형 부품은 최대 2개다. 그 부품은 왼쪽 끝, 오른쪽 끝, 가운데 브리지에 있다.
- 구현: YuNet 안경 기하에서 세 구역을 만들었다. 구역마다 1개, 이미지마다 최대 2개를 남긴다.
- 모양 조건: 세로로 긴 박스(높이/폭 > 1.3)는 버린다. 가로로 넓은 박스(폭/높이 > 1.6)는 가운데 구역에서만 허용한다.
- 박스 점수는 OWLv2 점수 × Grounding DINO 점수 × CLIP 카메라 확률이다.
- 같은 60장의 Claude 판단:
  - 54장에 맞은 부품이 있었다.
  - 부품 86개 중 76개(88%)가 맞았다.
  - 기록: [claude-audit-zone-shape-20261205.json](results/claude-audit-zone-shape-20261205.json)
- 이 조건은 같은 60장을 보고 정했다. 그래서 88%는 낙관적인 값이다. 새 표본으로 다시 확인해야 한다.
- 구역 조건은 제품에 대한 가정이다. 다른 위치에 있는 카메라는 놓친다.
- 카메라와 표시등은 아직 구별하지 않는다. 두 부품을 모두 `camera_part`로 본다.

### 3. 전체 1만 장 라벨링

- 설정: [camera_part_labels_all.json](../../configs/experiments/camera_part_labels_all.json)
- 실행 스크립트: [run_label_all_20261205.sh](run_label_all_20261205.sh)
- 일반 안경 이미지에도 같은 과정을 적용한다. 일반 안경에서 찾은 부품은 정의상 라벨링 오류다. 그래서 사람의 정답 없이도 오류율을 추정할 수 있다.
- 결과: pending

## 다음 단계

1. 1만 장의 자동 라벨에서 일반 안경의 오검출률과 카메라 안경의 부품 검출률을 split별로 본다.
2. 새 표본(validation)을 Claude가 검토하고, 일부는 사용자가 직접 확인한다.
3. 카메라 부품 탐지기를 학습한다. 학습 라벨에서 일반 안경은 부품 0개로 둔다.
4. 기존 모델과 합친다. 비교 조건은 모두 validation에서 정하고 test는 한 번만 본다.
   - OR: M4가 카메라 안경이라고 하거나 부품이 보이면 경보한다. 재현율을 올리려는 조건이다.
   - AND: 두 판단이 모두 카메라 안경일 때만 경보한다. 오탐을 줄이려는 조건이다.
   - 하나의 모델: YOLO11n에 `camera_part` 클래스를 더해서 한 번에 학습한다. Nano 비용이 M4와 비슷하다.
   - 분류기 head에 부품 점수를 넣는 방식은 validation의 작은 logistic head로 비교한다.
5. 공통 기준(N0, N1, P1, NV, 생성 영상)과 Nano 지연을 잰다.

## 결과와 해석

pending
