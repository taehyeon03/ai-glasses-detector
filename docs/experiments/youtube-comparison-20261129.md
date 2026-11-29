# 합성 사진과 유튜브 영상 사이의 성능 차이를 확인한다

## 고정한 비교

기존 작업 폴더에 있던 youtube-v1 세트를 복사했다.
원래 작업 폴더의 파일은 변경하지 않았다.
현재 초안은 19개 영상의 90개 구간으로 구성된다.
이 초안은 기존 결과의 82개 구간과 시간이 다르다.
이번 비교에는 comparison-20261129.json으로 고정한 사본을 사용한다.
기존 결과와 새 비교의 구간 수를 합치지 않는다.
모든 정답은 pending_human_review다.
이 상태의 성능은 잠정값이다.
사람이 확인한 구간만의 결과도 별도로 기록한다.
확인된 구간이 없으면 성능을 계산하지 않는다.

기존 MobileNet의 영상 실행은 카메라 안경 구간 44개 중 6개에서 경보를 냈다.
이 실행에서 일반 안경 구간 22개에는 경보를 내지 않았다.
이를 새로운 영상에서의 확정 성능으로 해석하지 않는다.
합성 테스트의 높은 성능이 영상에서도 유지된다고 가정하지 않는다.

MobileNet의 crop 기준과 MobileCLIP의 미세조정 조건을 비교한다.
구조를 맞춘 전역 대조군과 parts_gate도 비교한다.
모델마다 검증 F1으로 선택한 seed를 사용한다.
각각 MobileNet은 44이고 MobileCLIP은 42다.
전역 대조군과 parts_gate는 44다.
유튜브 결과를 보고 seed를 다시 선택하지 않는다.
각 모델의 임계값은 0.5로 유지한다.
ONNX의 변환 전후 출력을 검증 사진 5장에서 확인한 모델만 사용한다.

각 구간은 한 번만 디코딩한다.
모든 모델은 동일한 RGB 프레임을 받는다.
프레임은 초당 2개를 사용한다.
세 개 이상의 프레임에서 점수가 나와야 구간을 판정한다.
구간의 평균 점수로 경보를 정한다.
나머지는 판정 보류로 남긴다.
안경이 없는 구간은 이진 F1에 넣지 않는다.
같은 영상의 구간들을 독립적인 영상으로 세지 않는다.
결과는 구간별로 집계한다.
영상별 결과도 함께 남긴다.

새 영상의 평가를 보고 학습이나 전처리를 수정하면 해당 영상은 개발용 자료가 된다.
그 뒤의 최종 평가는 다른 채널이나 다른 영상으로 해야 한다.
카메라가 촬영 중인지는 이 평가의 대상이 아니다.

## 실행

```bash
python -m scripts.compare_youtube_models \
  --set youtube_test/comparison-20261129.json \
  --bundles ~/.local/share/ai-glasses-models/mobilenet-crop-s44 \
    ~/.local/share/ai-glasses-models/mobileclip-finetune-s42 \
    ~/.local/share/ai-glasses-models/matched-global-s44 \
    ~/.local/share/ai-glasses-models/parts-gate-s44 \
  --output /PRIVATE/youtube-comparison
```

영상은 디스크에 저장하지 않는다.
비교 과정에서도 프레임을 저장하지 않는다.
주소와 시간 구간 및 수치만 기록한다.
실패한 영상과 판정 보류도 상태 파일에 기록한다.
기록에는 모델의 해시와 세트의 해시를 포함한다.
