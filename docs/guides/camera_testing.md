# 실제 카메라와 촬영용 렌즈에 대한 평가

## 노트북에서 바로 확인하기

이 노트북에는 실행 환경과 선택한 모델을 설치했다.
기본 모델은 안경을 확대한 MobileNetV3-Small이다.
seed 44는 기존 실험의 검증 F1을 기준으로 선택했다.
실제 촬영의 결과를 보고 임계값을 조정하지 않는다.
임계값은 0.5다.

바탕화면의 `카메라 안경 테스트`를 실행한다.
터미널에서도 다음과 같이 실행할 수 있다.

```bash
bash tools/preview_camera.sh
```

프로그램에서 `카메라 시작`을 누른다.
다른 카메라를 사용하려면 시작하기 전에 카메라 번호를 바꾼다.
한 사람의 정면 얼굴이 화면에 들어오게 한다.
초록색 사각형은 모델 입력을 만드는 안경 영역의 추정치다.
이 사각형은 실제 카메라 렌즈를 검출한 박스가 아니다.
얼굴이 잡히지 않거나 여러 사람이 잡히면 판정을 보류한다.
카메라 안경 점수는 보정된 확률이 아니다.
안경이 없는 사람을 따로 걸러내는 모델은 아니다.

일반 안경의 오탐을 기록하려면 검사할 대상을 선택한다.
`2초 EMA 검사 저장`을 누른 뒤 최대 2초 동안 같은 대상을 비춘다.
초당 5장을 목표로 받은 프레임 10개에 EMA를 적용해 검사 1회로 계산한다.
초기 alpha는 0.3이다.
이는 검증으로 고른 최적값이 아니다.
10개가 제시간에 모이지 않으면 판정을 보류한다.
판정 보류는 전체 양성의 재현율 계산에서 성공으로 세지 않는다.
판정과 원본 점수는 ema-frames.jsonl과 ema-inspections.jsonl 및 ema-summary.json에 저장한다.
화면에 띄운 카메라 안경 사진을 비출 때는 화면 재촬영 항목을 선택한다.
이 결과는 실제 착용한 카메라 안경의 성능과 분리한다.
사진이나 동영상은 저장하지 않는다.
판정과 처리 시간은 사용자의 홈 폴더에만 기록한다.

기본 경로는 다음과 같다.

- 실행 환경: `/home/kth/.local/share/ai-glasses-camera-env`
- 선택한 모델: `/home/kth/.local/share/ai-glasses-models/mobilenet-crop-s44`
- 판정 기록: `/home/kth/.local/share/ai-glasses-field-evaluation/live-*/summary.json`
- 프레임별 판정: `/home/kth/.local/share/ai-glasses-field-evaluation/live-*/frame-predictions.jsonl`

정식 착용 실험에서 거리와 조명 및 제품 정보를 함께 남기려면 아래의 촬영 도구를 사용한다.
그 도구는 사진을 저장하므로 실시간 확인 도구와 용도가 다르다.

### 이 노트북에서 확인한 범위

2026년 11월 27일에 MobileNet 변환을 검사했다.
검증 사진 5장에서 PyTorch와 ONNX의 판정이 일치했다.
logit의 최대 절대 오차는 약 0.0000062였다.
관련 단위 검사 29개가 통과했다.
로컬 환경에서 저장된 검증 사진의 추론도 확인했다.
실제 카메라 0에서도 1280×720 프레임을 받았다.
그 프레임에서 얼굴의 기준점을 찾고 분류 점수를 계산했다.
한 프레임의 전처리와 추론은 약 17.75ms였다.
이 값은 반복해서 측정한 지연의 통계가 아니다.
센서와 화면 표시의 지연도 포함하지 않는다.
이 프레임에 대한 사람이 확인한 정답은 기록하지 않았다.
따라서 이 점검을 실제 환경의 정확도 평가로 세지 않는다.
이 점검에서 사진은 저장하지 않았다.

## 현재 가능한 범위

사용자는 노트북이나 USB 카메라를 사용할 수 있다.
현재 카메라 안경 실물은 없다.
일반 안경을 착용한 사진에서는 오탐률을 평가할 수 있다.
카메라 안경을 착용한 실제 재현율은 아직 측정할 수 없다.
일반 안경만 평가했을 때 카메라 재현율을 0이나 100으로 기록하지 않는다.
값은 null로 저장한다.

## 동의한 촬영을 기록하기

카메라 프로그램은 사용자가 직접 실행한다.
준비되지 않은 상태에서 카메라를 켜지 않는다.
촬영에 동의한 사람만 포함한다.
공개 저장소에 촬영한 사진을 올리지 않는다.

노트북 환경에는 `requirements/camera.txt`를 설치한다.
이 환경은 PyTorch가 없어도 된다.
`opencv-python-headless`는 촬영 화면을 표시하지 못한다.
노트북에는 GUI를 포함하는 `opencv-python`을 사용한다.

```bash
python -m tools.camera.record --output /PRIVATE/camera-sessions --person-group participant-01 --product ordinary-01 --label ordinary_glasses --domain real_worn --consent-confirmed
```

화면에서 SPACE를 누르면 한 번의 검사를 기록한다.
검사 하나는 1초 간격의 5개 프레임으로 구성한다.
Q를 누르면 종료한다.
프레임 5개를 검사 5회로 세지 않는다.
같은 사람의 세션은 학습과 최종 평가에 나누어 넣지 않는다.
실제 조건을 기록하려면 거리와 조명 및 시점 인수를 추가한다.

화면에 표시한 사진을 재촬영할 때는 `--domain screen_recapture`를 사용한다.
그 결과를 real_worn과 합치지 않는다.
실물 없이 real_worn의 카메라 안경 양성 자료를 기록하려고 하면 프로그램은 중단한다.

## 고정한 모델로 평가하기

검증에서 선택한 체크포인트를 ONNX로 내보낸다.
PC에서 PyTorch의 출력과 ONNX의 출력을 비교한다.
그 검증은 Nano에서의 성공을 뜻하지 않는다.

```bash
python -m tools.export.global_local --run /PRIVATE/selected-run --output /PRIVATE/model-bundle
python -m tools.evaluation.camera_sessions --bundle /PRIVATE/model-bundle --sessions /PRIVATE/camera-sessions --output /PRIVATE/field-evaluation
```

노트북에서 평가할 때는 모델 묶음과 촬영한 자료가 필요하다.
얼굴의 기준점이 검출되지 않으면 재촬영이 필요한 검사로 기록한다.
그 검사를 일반 안경으로 판정하지 않는다.
완료한 검사 비율과 재촬영 비율을 함께 보고한다.
표준 판정은 5개 프레임 점수의 평균에 임계값 0.5를 적용한다.
이 규칙은 실제 평가 전에 고정한다.
다른 규칙은 별도 실험으로 비교한다.
오프라인 사진의 처리 시간은 카메라의 센서 지연을 포함하지 않는다.
Nano에서는 실제 입력부터 결과까지의 지연을 다시 측정한다.

## 촬영용 렌즈의 정답을 표시하기

300장에 대해 사용자 검토용 인터페이스를 준비했다.
촬영용 렌즈의 개구부를 표시한다.
안경의 광학 렌즈도 별도로 표시한다.
장식용 리벳과 표시등을 구분한다.
제품 참고 자료와 대조한 상태를 기록한다.
가려진 카메라에 상상의 박스를 그리지 않는다.
원래 클래스와 충돌하면 검토 대기로 남긴다.
주석은 추가 기록으로 보존한다.
원래 이미지와 릴리스 라벨은 수정하지 않는다.

서버는 5070 Ti에서 loopback에만 연다.

```bash
python -m tools.annotation.serve --metadata /mnt/data/ai-glasses-research/mobile-views-v1/metadata.json --selection /mnt/data/ai-glasses-research/runs/mobile-evidence-20261127/evidence-v3/occlusion-selection.json --product-manifest /home/kth/.local/share/ai-glasses-datasets/20261127-v1/manifest.csv --output /mnt/data/ai-glasses-research/camera-annotations/validation.jsonl
```

노트북에서 SSH로 연결한다.

```bash
ssh -L 17882:127.0.0.1:17882 5070ti
```

브라우저에서 `http://127.0.0.1:17882`를 연다.
서버가 자동으로 사진의 정답을 확정하지 않는다.
검증 주석은 평가에만 사용한다.
부위에 대한 감독 학습에는 학습 분할의 별도 주석이 필요하다.
