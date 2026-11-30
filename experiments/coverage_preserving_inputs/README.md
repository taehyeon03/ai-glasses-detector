# 안경 전체를 보존하면 놓친 부품의 정보를 보완할 수 있는가

## 원래 발표에서 이번 실험까지

중간발표 PPT 12쪽은 작은 차이를 확대해서 보는 접근을 제시했다.
47쪽은 DINOv2를 비교 모델로 제시했다.
48쪽은 전체 입력과 안경 crop을 비교하도록 제시했다.
이전 실험에서는 작은 crop에 표시한 부품이 포함되지 않는 사례를 확인했다.
이번에는 안경 전체를 보는 특징을 버리지 않도록 바꾼다.
전체 특징과 양쪽의 세부 특징을 함께 평균한다.
이는 원래 발표 이후에 추가한 방법이다.
촬영용 렌즈를 검출하는 모델이라고 부르지 않는다.

## 결과를 보기 전에 고정한 가설

안경 전체를 함께 보면 작은 crop이 놓친 부품을 보완할 수 있다.
그 효과가 세부 위치에 의존하는지도 대조한다.
영상의 성능을 본 뒤 위치나 결합 비율을 바꾸지 않는다.
제품의 구조와 배경도 함께 포함될 수 있다.
따라서 성능이 높아져도 그 이유를 렌즈 인식으로 단정하지 않는다.

## 비교 조건

모든 분류기는 770개의 변수를 학습한다.
기존 평균 특징의 선형 분류기를 기준으로 삼는다.
DINOv2와 학습 일정은 고정한다.
학습 seed는 42부터 46까지다.
임계값은 0.5다.
학습은 15 epoch 동안 수행한다.
체크포인트는 합성 데이터의 validation으로 선택한다.
각 실행의 test는 선택 후 한 번만 평가한다.

| 조건 | 사용하는 특징 | 유효 토큰 수 |
| --- | --- | --- |
| local_all | 기존 세 부위 | 48 |
| context_only | 안경 전체 | 16 |
| context_edges | 안경 전체와 기존 양쪽 | 48 |
| context_random_17 | 안경 전체와 임의 위치 두 곳 | 48 |
| context_random_29 | 안경 전체와 임의 위치 두 곳 | 48 |
| context_random_43 | 안경 전체와 임의 위치 두 곳 | 48 |

안경 전체는 기존에 저장한 224×224 입력의 특징이다.
세부 입력은 112×112다.
각 입력의 특징을 4×4로 모은 뒤 사용한다.
local_all의 기존 실행 다섯 개를 재사용한다.
새로 학습할 실행은 25개다.
주된 비교는 context_edges와 local_all이다.
보조 비교는 context_edges와 세 random 조건의 평균이다.
영상과 seed를 함께 다시 뽑는 bootstrap을 2,000번 수행한다.
유효 토큰은 context_edges와 local_all에서 같다.
다만 두 조건이 사용하는 원본의 범위와 해상도는 다르다.
이 차이는 이번 실험에서 바꾸려는 조건이다.

모든 조건에는 동일한 전체 특징과 세부 특징의 캐시가 있다.
전체 입력과 세부 입력 세 개를 모두 계산하는 공통 파이프라인을 기준으로 한다.
안 쓰는 입력을 제거해서 배포하면 조건별 계산량이 달라질 수 있다.
따라서 이 실험을 Nano에서 계산량까지 동일한 모델 비교로 해석하지 않는다.

데이터와 revision은 [설정](../../configs/experiments/coverage_preserving_inputs.json)에 있다.
같은 제품이 학습과 validation 및 test에 등장한다.
영상 19개는 이미 방법을 정하는 데 사용한 개발 자료다.
이 자료로 처음 보는 제품의 최종 성능을 주장하지 않는다.

## 위치 검수와 독립성

사용자의 기록 38개를 보존한다.
원본 주석에서 객체의 종류나 확인 상태를 바꾸지 않는다.
제조사 자료는 카메라와 표시등이 별도 부품임을 뒷받침한다.
그 사실만으로 모든 영상에서 두 부품의 위치가 확정되지는 않는다.
현재 위치 후보를 이용한 포함 여부와 클래스의 정답을 구분한다.
새 crop의 위치를 사용자 주석에 맞춰 조정하지 않는다.
기존에 저장한 crop을 그대로 사용한다.

## 실행과 기록

```bash
python -m camera_glasses.training.context_regions --config configs/experiments/coverage_preserving_inputs.json --runs /mnt/data/ai-glasses-research/runs/coverage-preserving-inputs-20261130
python -m tools.evaluation.evaluate_context_regions --config configs/experiments/coverage_preserving_inputs.json --runs /mnt/data/ai-glasses-research/runs/coverage-preserving-inputs-20261130 --output /mnt/data/ai-glasses-research/runs/coverage-preserving-evaluation-20261130
```

학습과 검증의 loss와 accuracy와 F1 및 혼동행렬을 매 epoch 기록한다.
테스트에서도 같은 지표를 기록한다.
실행의 commit과 명령 및 환경을 저장한다.
실패한 실행도 보존한다.
체크포인트와 얼굴 이미지는 비공개 서버에 둔다.
수치만 이 폴더의 results에 공개한다.
결과를 확인한 뒤 완료한 범위와 다음 질문을 이 문서에 추가한다.

## 실제 환경에서의 평가

- 독립적인 새 영상: pending
- 실제 착용한 카메라 안경: pending
- 노트북 또는 USB 카메라: pending
- Jetson Nano 4GB: pending
- Nano에서 측정한 지연과 최대 RAM: pending
- 30분 동안 동작한 결과: pending


## 첫 결과를 본 뒤 추가한 대조 조건

첫 비교에서 context_edges의 F1은 75.90%였다.
기존 local_all의 F1은 89.43%였다.
차이는 −13.53 pp였다.
영상과 seed를 반영한 95% 구간은 −27.00부터 −4.36 pp였다.
이 실패 결과를 유지한다.

이 비교에서는 전체 입력을 추가하면서 중앙의 세부 입력을 뺐다.
따라서 낮아진 성능의 원인을 전체 입력의 추가만으로 설명할 수 없다.
첫 결과를 본 뒤 아래 대조 조건을 추가했다.
이 조건들은 첫 실험의 사전 계획에 포함되었던 것처럼 기록하지 않는다.
설정은 [후속 대조 조건](../../configs/experiments/coverage_preserving_followup.json)에 고정했다.

| 조건 | 포함하는 입력 | 유효 토큰 수 |
| --- | --- | --- |
| edges_only | 양쪽 세부 입력 | 32 |
| bridge_only | 중앙 세부 입력 | 16 |
| context_all | 전체 입력과 기존 세 부위 | 64 |

context_edges와 edges_only를 비교하면 양쪽 세부 입력을 유지한 채 전체 입력을 추가한 효과를 볼 수 있다.
context_all과 local_all을 비교하면 기존 세 부위를 유지한 채 전체 입력을 추가한 효과를 볼 수 있다.
local_all과 edges_only를 비교하면 양쪽 세부 입력을 유지한 채 중앙 입력을 추가한 효과를 볼 수 있다.
토큰 수는 표에 적은 것처럼 달라진다.
세부 입력을 정하는 기하와 학습 일정은 바꾸지 않는다.
결합 비율을 영상에 맞춰 탐색하지 않는다.
중앙에서 추출한 특징에도 주변 문맥이 반영된다.
따라서 중앙 조건이 높더라도 실제 카메라가 중앙에 있다는 뜻은 아니다.
