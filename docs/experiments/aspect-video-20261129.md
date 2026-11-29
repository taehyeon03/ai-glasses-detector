# 영상의 비율을 보존하는 전처리를 비교한다

## 가설

기존 검출 입력은 원본을 224×224로 바꾼다.
정사각형 학습 사진과 가로 영상에서 기준점 사이의 거리 비율이 달라진다.
이 차이가 안경을 잘라내는 범위에 영향을 줄 수 있다.
이번 비교는 그 영향을 다른 변경과 분리한다.
성능이 반드시 좋아진다고 가정하지 않는다.

## 고정한 조건

원본과 같은 비율로 검출 입력을 줄인다.
남은 공간은 기존 평균 RGB 값으로 채운다.
얼굴 기준점은 이 정사각형 좌표에서 찾는다.
안경과 지역 crop의 좌표는 padding과 scale을 역으로 적용해서 원본에 옮긴다.
지역의 위치를 옮긴 다음 기준점 거리를 다시 계산하지 않는다.
이렇게 하면 비율이 다른 좌표에서 거리 규칙을 다시 적용하는 오류를 피한다.

검출 입력의 크기는 두 조건 모두 224다.
분류기에 넣는 안경 crop의 크기도 두 조건 모두 224다.
분류기에는 기존 학습과 같은 resize를 적용한다.
이번 변경은 검출 좌표계에만 적용한다.
학습된 가중치와 임계값 0.5는 바꾸지 않는다.
선택한 seed도 바꾸지 않는다.

MobileNet과 MobileCLIP 및 전역 대조군과 proposed를 비교한다.
각 모델은 stretch와 letterbox 조건을 각각 사용한다.
각 구간은 한 번만 디코딩한다.
여덟 조건 모두 같은 RGB 프레임을 받는다.
기존의 19개 영상과 90개 구간을 사용한다.
이 자료는 이제 개발용 평가 자료다.
이 자료를 보고 바꾼 방법의 최종 일반화 성능은 새 영상에서 확인해야 한다.
기존 정답은 모두 pending_human_review다.

## 확인한 검사

정사각형 입력에서는 기존 학습 전처리와 같은 픽셀을 만드는 검사가 통과했다.
가로와 세로 입력의 좌표를 원본으로 되돌리는 검사도 통과했다.
padding에만 걸친 지역은 유효하지 않은 지역으로 처리한다.
관련 검사 15개가 통과했다.

동일한 검증 사진을 가로 화면에 놓는 점검에서는 crop 높이가 바뀌었다.
stretch에서는 110픽셀이었다.
letterbox에서는 154픽셀이었다.
좌표 변환으로 예상한 높이는 약 167픽셀이었다.
이 값은 사람이 그린 정답 박스가 아니다.
실제 영상의 성능은 별도로 측정한다.

## 실행 기록

첫 실행은 CPU 추론 세션 사이의 대기 부하 때문에 중단했다.
그 실행의 로그와 부분 결과는 삭제하지 않았다.
모델마다 별도 세션이 있어서 대기 중인 스레드가 CPU를 계속 사용할 수 있었다.
두 번째 실행에서는 ORT의 스레드를 하나로 정했다.
대기 중의 spinning도 끈다.
OpenCV도 스레드를 하나로 정했다.
영상 두 개를 동시에 평가한다.
각 작업자는 별도 검출기와 추론 세션을 사용한다.
한 검증 사진에서 스레드 수 1과 4의 점수가 일치하는지도 확인했다.
이 점검은 전체 자료에서 수치가 동일하다는 보장은 아니다.
따라서 두 전처리의 비교는 새 실행 안에서 짝을 맞춘다.

실행 소스는 50f2321이다.
실행 유닛은 glasses-youtube-aspect-r2-20261129.service다.
비공개 결과 경로는 `/home/kth/.local/share/ai-glasses-field-evaluation/youtube-aspect-r2-20261129`다.
실행 상태는 그 폴더의 status.json에 있다.
완료하지 않은 값을 결과로 채우지 않는다.

```bash
python -m scripts.compare_youtube_models \
  --set youtube_test/comparison-20261129.json \
  --geometry-policies stretch letterbox \
  --workers 2 --opencv-threads 1 --ort-threads 1 \
  --bundles ~/.local/share/ai-glasses-models/mobilenet-crop-s44 \
    ~/.local/share/ai-glasses-models/mobileclip-finetune-s42 \
    ~/.local/share/ai-glasses-models/matched-global-s44 \
    ~/.local/share/ai-glasses-models/parts-gate-s44 \
  --output /PRIVATE/youtube-aspect-run
```

## 해석할 때 지킬 사항

letterbox224에서는 얼굴의 유효 해상도가 낮아질 수 있다.
따라서 비율 보존이 검출 성공률을 항상 높인다고 보지 않는다.
F1과 함께 판정 보류 및 전체 양성 중 경보 비율을 보고한다.
두 조건에서 모두 판정한 구간만의 비교도 따로 한다.
성능이 낮아지더라도 그 결과를 남긴다.
검출 해상도를 높이는 비교는 별도의 조건으로 둔다.

스레드 설정의 근거는 [ONNX Runtime 공식 문서](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)에 있다.
