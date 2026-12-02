# 허가된 자체 영상에서 중요한 위치와 특징 확인하기

## 원래 발표에서 이번 실험까지

기존 기록에 따르면 중간발표 12쪽은 작은 차이를 확대하는 접근이다.
47쪽과 48쪽은 DINO와 입력 영역 비교를 제안했다.
이번 세션에서 원본 PPT를 다시 열어 확인하지는 않았다.
기존 기록은 `experiments/important_regions/README.md`에 있다.
기존 위치 분석은 외측 입력의 평균 효과가 높았으나 부위 간 차이를 확정하지 못했다.
과거 미확인 외부 영상 결과를 새로운 승인 자료의 결과로 취급하지 않는다.
이번에는 사용 허가가 기록된 자체 영상만 사용한다.
새 모델을 고르거나 학습하지 않는다.

## 확인하려는 문제와 사전 계획

외측과 눈 사이 입력 중 어떤 위치의 정보가 현재 분류 점수에 더 기여하는지 확인한다.
물리적인 카메라 개구부와 표시등을 구분한 정답은 아직 없다.
따라서 기하학적 위치의 민감도와 실제 부품의 중요도를 구분한다.
오른쪽이 항상 더 중요하다는 가설을 전제로 두지 않는다.

기존 점수와 독립적으로 정한 정면 구간의 중간 프레임 7장을 모두 사용한다.
카메라 안경은 영상 3개의 4장이다.
일반 안경은 영상 3개의 3장이다.
이 자료는 개발용이며 새 제품에 대한 독립 최종 시험이 아니다.
카메라 안경 영상 수가 5개 미만이므로 보편적인 부품 순위를 확정하지 않는다.

두 기존 분류기와 seed 42–46을 고정한다.
각 원본에서 같은 면적의 작은 창과 큰 창을 각각 이동한다.
세 crop의 5×5 격자와 두 제거 방법을 비교한다.
원본에 개입한 뒤 모든 crop을 재생성하고 검출 기하는 고정한다.
동일 입력 대조군과 원본 해시 및 모델 해시를 검사한다.
사진을 영상 안에서 먼저 평균하고 영상을 같은 비중으로 집계한다.
seed를 독립적인 영상처럼 세지 않는다.
확률 감소와 logit margin 감소를 함께 기록한다.
같은 지도에서 고른 최대 반응은 탐색용 후보로만 취급한다.

## 비교 조건과 기록

- 설정: `configs/experiments/owned_region_importance.json`
- 승인된 원본: `data_manifests/video/approved_sources_20261202.json`
- 프레임 지문: `data_manifests/video/owned_region_importance_20261203.json`
- 데이터 revision: `0d8cef1decdbd80bcce5aacd6f36a093c71af3cc`
- 비공개 원본과 checkpoint: `/mnt/data/ai-glasses-research/`
- 실행: `python -m tools.evaluation.important_regions --config configs/experiments/owned_region_importance.json --output RUN_DIRECTORY`
- 집계: `python -m tools.reporting.important_regions --run RUN_DIRECTORY --output OUTPUT_DIRECTORY`
- 검증: `python -m tools.experiments.validate_run RUN_DIRECTORY`

이 실험은 재학습하지 않으므로 epoch별 학습 지표를 만들지 않는다.
원본 판정의 일반 안경 오탐률과 카메라 안경 재현율을 별도로 기록한다.
작은 프레임 집합의 수치를 전체 영상의 EMA 성능으로 설명하지 않는다.
영상 전체에서 검출이 실패한 구간은 이전 평가의 분모와 보류 기록에 남아 있다.
새 분석의 표본은 정면 구간에 제한되었다고 명시한다.

## 결과와 다음 실험

실행 전 계획이다. 수치는 실행과 검증 후 추가한다.
위치의 차이가 불명확하면 그 결과를 보존한다.
다음 단계에서는 색상·국소 경계·미세 무늬와 전체 형태의 영향을 분리한다.
그 개입도 같은 위치와 같은 면적의 대조 조건을 사용한다.
자료 수가 부족한 경우 더 많은 계산을 독립 제품 수의 대체물로 취급하지 않는다.
카메라와 표시등 및 테의 물리적인 정답은 별도로 확인해야 한다.
Jetson Nano 측정은 pending이다.
코드와 설정 및 수치만 아침에 공개한다.
얼굴 이미지와 체크포인트는 공개하지 않는다.
