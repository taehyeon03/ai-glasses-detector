# 모델 이름과 기존 실험 ID

발표 자료와 결과표에는 입력 또는 학습 방식이 드러나는 이름을 쓴다.
기존 로그에서 가중치와 실행 설정을 찾을 때는 오른쪽의 실험 ID를 쓴다.

| 발표와 결과표에 쓰는 이름 | 기존 실험 ID |
| --- | --- |
| 대필의 YOLOE + MobileCLIP | `M0` |
| 재학습한 YOLOE + MobileCLIP | `M0r` |
| 안경 영역 MobileNet | `M1` |
| 흔들림을 증강한 MobileNet | `A1` |
| 넓은 안경 영역 DETR | `M2` |
| 세 부위 DINOv2 (최댓값) | `M3` |
| 전체 화면 YOLO11n | `M4` |
| 전체 화면 MobileCLIP | `M5` |
| YOLOE + CLIP ViT-B/32 | `M6` |
| 안경 부품 YOLO11n | `L1` |
| 전체 안경과 부위를 결합한 MobileNet | `parts-gate-s44` |

안경 부품 YOLO11n은 기본 모델의 점수와 조합할 수 있는 별도 검출기다.
이 모델의 체크포인트는 렌즈와 표시등을 같은 클래스로 취급한다.
전체 안경과 부위를 결합한 MobileNet은 자체적으로 여러 입력 영역을 처리한다.

[기본 모델 평가](evaluation.md) · [안경 부품 검출기를 붙인 평가](camera-part-evaluation.md)
