# 같은 영상으로 다른 사람의 모델을 평가하기

학습 PC에 접속하지 않고 실행한다.
영상 19개의 주소와 구간은 `data_manifests/video/comparison_20261129.json`에 있다.
이 문서는 Linux 또는 WSL에서 실행하는 절차다.
영상의 클래스 정답은 잠정 상태다.
현재 자료는 개발용이다.
현재 목록 19개의 이용 허락은 확인하지 않았다.
[영상의 이용 근거](video_source_permissions.md)를 함께 확인한다.
원본이나 프레임의 추출 및 공유가 허용된 자료를 준비해서 사용한다.
목록 확인에는 영상 다운로드가 필요하지 않다.

## 1. 설치하고 목록 확인하기

```bash
git clone --branch experiments/ema-decisions https://github.com/taehyeon03/ai-glasses-detector.git
cd ai-glasses-detector
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/video_windows.txt
sudo apt-get install ffmpeg
python -m tools.evaluation.export_video_windows --check
```

`--check`는 영상을 받지 않고 목록만 검사한다.
모델 가중치는 이 단계에서 필요하지 않다.

## 2. 이용 가능한 원본 파일에서 프레임 만들기

허락받은 원본 파일이나 직접 촬영한 영상을 준비한다.
허락받은 기존 영상은 원래 시간축과 같은 파일을 사용한다.
일부만 잘라 받은 파일은 그 파일의 시각에 맞춘 새 구간 목록을 작성한다.

로컬 영상 목록의 최소 예시는 다음과 같다.
`local-set.json`에 저장한다.

```json
{
  "cases": [{
    "id": "own-glasses-01",
    "review": {"status": "pending_human_review"},
    "segments": [{"start": "0:00", "end": "0:02", "label": "ordinary_glasses", "view": "frontal"}]
  }]
}
```

정답을 확인하지 않았다면 label은 unknown으로 적는다.
정답을 사람이 확인한 경우에만 review.status를 confirmed로 바꾼다.
직접 촬영한 카메라 안경이 아직 없으므로 양성의 실제 착용 재현율을 측정했다고 주장하지 않는다.

`local-sources.json`에는 영상 파일의 위치와 이용 근거를 적는다.
다음 예시의 이용 근거는 실제 상황에 맞게 바꾼다.
파일 경로는 이 JSON 파일이 있는 위치를 기준으로 한다.

```json
{
  "own-glasses-01": {
    "path": "videos/own-glasses-01.mp4",
    "permission_basis": "self_recorded",
    "rights_holder": "actual creator",
    "redistribution_allowed": false
  }
}
```

```bash
python -m tools.evaluation.export_video_windows \
  --set local-set.json --local-sources local-sources.json \
  --output data/local-video-windows
```

이 명령은 YouTube에 접속하지 않는다.
대응하는 로컬 파일이 없으면 실패로 기록한다.
온라인 영상으로 자동 대체하지 않는다.
도구가 이용 근거의 진위를 판단하지는 않는다.

기존 19개 목록에도 같은 옵션을 쓸 수 있다.
local-sources.json의 키를 comparison_20261129.json의 case ID와 맞추면 된다.

기존 온라인 추출 기능도 남아 있다.
그 기능의 존재가 자동 접근이나 다운로드의 허락을 의미하지 않는다.
이용 근거와 서비스 조건을 확인한 경우에만 사용한다.

```bash
python -m tools.evaluation.export_video_windows --limit 1 --output data/video-smoke
```

이후 예시에서는 추출 폴더를 data/shared-video-windows라고 가정한다.
다른 경로를 사용했다면 dataset.json의 경로를 맞춘다.

기본은 지정된 각 구간의 첫 2초다.
초당 5장씩 최대 10장을 저장한다.
이는 과거의 구간 전체 평균 평가와 다른 프로토콜이다.
기존 90구간 전체를 2초씩 나누려면 `--all-windows`를 추가한다.
마지막에 남는 2초 미만의 구간도 목록에 남긴다.
10장이 부족한 구간은 판정 보류로 센다.
기존 결과와 비교할 때는 동일한 window_policy를 사용한다.

저장되는 파일은 다음과 같다.

- `dataset.json`: 검사 구간과 프레임의 ID 및 원본 RGB 해시.
- `frames/`: 각자 PC에서 받은 원본 해상도의 PNG.
- `prediction-template.jsonl`: 모델 점수를 넣을 형식.
- `status.json`: 완료한 구간과 다운로드 실패 수.

한 번 쓴 출력 폴더를 덮어쓰지 않는다.
실패하면 실패 기록을 보존하고 새 폴더로 재실행한다.
유튜브 접근 제한으로 실패할 수 있다.
그 경우 모델의 오분류와 다운로드 실패를 구분한다.
실패한 구간을 결과에서 자동으로 제외하지 않는다.

같은 URL도 배포되는 영상 형식이 바뀔 수 있다.
엄밀하게 비교하려면 프레임의 RGB 해시가 같은지 확인한다.
동일한 추출 폴더를 팀 내부에 전달하려면 해당 공유 범위도 허용되는지 확인한다.
그 폴더의 경로는 상대 경로이므로 다른 PC로 이동할 수 있다.
원본 얼굴 이미지와 동영상은 Git에 올리지 않는다.

## 3. 본인 모델의 점수 만들기

`dataset.json`의 frames를 순회해서 각 이미지를 추론한다.
카메라 안경 점수는 0부터 1 사이로 출력한다.
높을수록 카메라가 있는 안경으로 판단한다는 뜻이다.
전처리는 각 모델에 맞게 적용한다.
다만 입력 프레임의 원본 RGB는 바꾸거나 교체하지 않는다.
검출 실패나 여러 사람이 겹치는 경우에는 null을 기록한다.
각 줄은 다음 형식이다.

```json
{"frame_id":"dataset.json에 있는 ID","rgb_sha256":"같은 프레임의 RGB 해시","camera_score":0.82}
```

`prediction-template.jsonl`을 참고해 `predictions.jsonl`을 만든다.
템플릿의 null은 추론 결과가 아니다.
그대로 평가하면 모두 판정 보류가 된다.
모델 이름과 가중치의 해시 및 전처리를 별도로 기록해서 함께 공유한다.
학습이나 임계값 선택에 사용한 자료도 명시한다.

이 저장소의 ONNX 묶음을 가지고 있다면 선택적으로 다음 adapter를 쓸 수 있다.

```bash
python -m pip install 'onnxruntime>=1.17,<2' 'opencv-python>=4.8,<5'
python -m tools.evaluation.predict_video_windows \
  --dataset data/shared-video-windows/dataset.json \
  --bundle /path/to/model-bundle \
  --output predictions.jsonl
```

이 adapter는 점수 파일 옆에 모델 해시와 전처리를 기록한 metadata.json도 만든다.
집계 도구는 이 정보가 있으면 보고서 설정에 함께 남긴다.
이 adapter는 저장소의 bundle 형식만 지원한다.
임의의 ONNX 파일을 그대로 받는 도구는 아니다.
묶음에는 `manifest.json`과 `model.onnx` 및 `face_detection_yunet_2023mar.onnx`가 필요하다.
학습한 모델 파일은 Git에 포함하지 않았다.
우리 모델과 같은 결과를 재현하려면 같은 묶음을 팀 내부에서 따로 전달받아야 한다.
본인 모델의 JSONL을 만드는 데는 우리 모델이 필요하지 않다.

## 4. 공통 EMA 규칙으로 집계하기

```bash
python -m tools.evaluation.score_video_windows \
  --dataset data/shared-video-windows/dataset.json \
  --predictions predictions.jsonl \
  --alpha 0.3 --threshold 0.5 \
  --output runs/my-model-ema
```

초기 EMA는 첫 점수다.
이후에는 `새 EMA = 0.3 × 현재 점수 + 0.7 × 이전 EMA`다.
2초 구간마다 상태를 초기화한다.
10개 프레임이 모두 유효할 때 마지막 EMA를 임계값과 비교한다.
프레임이 없거나 점수가 null이면 판정 보류가 될 수 있다.
판정 보류를 음성 판정으로 바꾸지 않는다.
alpha 0.3과 임계값 0.5는 시작 설정이다.
EMA의 최적 설정이라고 검증된 값이 아니다.
최종 시험을 보기 전에 개발 자료에서 정한 값으로 고정해야 한다.

다음 결과가 저장된다.

- `report.json`: 판정한 검사의 F1과 혼동행렬, 보류를 포함한 재현율, 일반 안경의 오탐률.
- `report.md`: 사람이 읽는 요약.
- `config.json`: 입력 파일의 해시와 실제 명령 및 Git commit.

`report.json`의 confusion_with_abstentions는 열 세 개를 사용한다.
열의 순서는 일반 안경과 카메라 안경 및 판정 보류다.
같은 영상에서 나온 여러 구간을 독립적인 영상으로 세지 않는다.

## 5. 무엇을 검증한 결과인지 구분하기

이 평가는 영상 시각상 2초에 해당하는 10장의 판정이다.
파일을 빠르게 추론했다고 실제 카메라에서 2초 안에 결과가 나온 것은 아니다.
실제 지연은 노트북과 Nano에서 별도로 측정해야 한다.
카메라가 없는 스마트 안경을 충분히 포함한 평가도 아직 필요하다.
촬영 각도의 목록 표시는 잠정 정보다.
기하학적인 중앙 crop을 실제 연결부라고 해석하지 않는다.

다른 사람에게는 저장소의 브랜치와 이 문서 주소를 전달하면 된다.
같은 모델을 재현할 때는 배포 권한이 있는 모델 묶음을 별도로 전달한다.
메시지나 모델 파일을 자동으로 다른 사람에게 보내는 작업은 하지 않았다.
