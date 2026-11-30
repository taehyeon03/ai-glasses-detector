# 실행 환경

저장소의 최상위 폴더에서 필요한 파일을 선택합니다.
기존 모델을 노트북에서 실행할 때는 학습 환경이 필요하지 않습니다.

| 파일 | 용도 |
| --- | --- |
| camera.txt | 노트북 카메라와 ONNX 추론 |
| video.txt | 카메라 환경에 공개 영상 평가 기능을 추가 |
| training.txt | PC에서 기본 분류기를 학습 |
| mobilenet.txt | MobileNet과 전역·부위 모델을 PC에서 학습 |
| teacher_student.txt | DINOv2 교사와 경량 학생을 PC에서 비교 |
| region_analysis.txt | GPU에서 입력 영역과 영상의 가림 효과를 비교 |

```bash
python -m pip install -r requirements/video.txt
```

카메라 환경은 화면을 표시하는 OpenCV를 사용합니다.
서버의 학습 환경은 화면을 표시하지 않는 OpenCV를 사용합니다.
두 용도는 서로 다른 가상 환경에서 실행합니다.
Nano에서 사용할 환경은 실제 보드의 JetPack 버전에 맞춰 별도로 검증합니다.
