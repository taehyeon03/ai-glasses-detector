# 발표와 보고서에 넣을 모델 그림

## 결과 그래프

| 파일 | 보여주는 조건 |
| --- | --- |
| `01-synthetic-image-test` | 합성 이미지 고정 test에서 모델별 Macro-F1을 비교한다. 대필의 기존 모델은 학습 자료와 중복이 있는지 확인하지 못했다. |
| `02-direct-footage` | 승인된 실촬영 양성 45프레임의 재현율을 보여준다. 일반 안경은 직접 촬영 105프레임과 Nano 998프레임에서 오탐률을 따로 집계한다. |
| `03-seedance-before-after` | 같은 영상 40편에서 원본과 Nano 공간 재현의 Macro-F1을 비교한다. 수치는 영상 단위다. |
| `04-part-evidence-tradeoff` | Nano 공간 재현에서 고정 문턱과 L1을 추가한 문턱을 비교한다. 일반 안경 오탐과 카메라 안경 정탐을 각각 센다. |
| `05-nano-throughput` | 저장된 프레임을 실제 Nano에서 처리한 속도를 비교한다. 점선은 초당 5장을 표시한다. |
| `06-representative-learning-curves` | MobileNet과 DINOv2 및 YOLO11n과 CLIP의 대표 학습 로그를 보여준다. 점선은 선택한 epoch 또는 학습 단계다. |

Seedance에 점이 없는 버전은 그 영상 40편의 같은 조건에서 채점 기록이 없다.
실제 Nano에서 카메라 안경을 촬영한 재현율은 아직 없다.
최신 실촬영 그래프는 원본 승인 목록의 해시를 대조한 45프레임으로 계산했다.
일반 안경의 두 자료는 프레임 단위를 유지했다.
직접 촬영 그래프의 L1은 다른 모델과 같은 문턱 0.5를 썼다.
Seedance의 L1 단독 결과는 합성 검증에서 정한 부품 문턱을 썼다.
벤치마크 FPS에는 새 프레임을 카메라에서 가져오는 시간과 웹 전달 시간이 들어 있지 않다.

[공통 평가](evaluation.md) · [승인된 실촬영 재집계](data/approved-model-variants-20261205.json) · [L1을 포함한 최신 Nano 실측](data/nano-part-timings-20261205.json)

## 모델 구조도

[M4 YOLO11n 상세 구조도](yolo11n-architecture.md)에서 P3·P4·P5가 결합되는 과정과 각 위치에서 박스를 예측하는 방식을 볼 수 있다.

영어와 한국어를 각각 생성한다.
공통 비교표에 있는 18개 버전과 L1 및 전체 안경과 부위를 결합한 MobileNet에 개별 그림이 있다.
추가 6개 페이지는 L1 결합, DINO 풀링, DETR 입력 영역, 전체와 부위 결합 대조, 교사와 학생, 배포 경량화를 다룬다.
그래프의 실험 ID는 기존 로그를 찾아갈 때 사용하는 이름이다.
같은 구조에서 seed나 체크포인트만 다른 경우는 여러 장의 그림으로 반복하지 않았다.
후보를 만드는 L1 그림은 입력을 공유하도록 수정한 현재 절차를 보여준다.
기존 성능에 쓰인 L1 체크포인트는 수정 전 자동 라벨로 학습했다.

- `en/`과 `ko/`에 각각 성능 그래프 PNG와 SVG가 있다.
- `architectures/`에서는 각 구조의 PNG와 SVG를 따로 쓸 수 있다.
- `model-architecture-atlas.pdf`는 구조도 26장을 한 파일로 묶은 것이다.
- `components/`에는 구조를 이루는 개별 블록과 연결 화살표를 투명 배경 SVG로 뒀다. `index.json`에 모델별 파일이 연결된다.

원본 로그와 구성에서 그림을 다시 만든다.

```bash
python -m tools.reporting.presentation_figures --out /path/to/model-paper-figures --language both
```

한국어 그림을 만드는 시스템에 나눔고딕이 없으면 `--korean-font`에 설치한 한글 폰트 파일의 경로를 준다.
[재현 코드](../../tools/reporting/presentation_figures.py) · [모델 카드](../../models/README.md) · [발표 흐름](presentation-outline.md)
