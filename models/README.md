# 대표 모델 3개

실험이 많아서 지금 기준으로 가장 좋은 모델만 여기에 모았습니다.
각 폴더의 README에 선택 이유, 성능, 코드·설정 위치, 가중치 위치가 있습니다.
가중치(`.pt`, `.onnx`)는 Git에 올리지 않습니다.

| 폴더 | 만든 사람 | 방식 | 대표 성능 | Nano |
| --- | --- | --- | --- | --- |
| [daepil_yoloe_mobileclip](daepil_yoloe_mobileclip/README.md) | 대필이 | YOLOE-26n 안경 crop + MobileCLIP-S0 (블러 증강) + 2단계 경고 | 실촬영 11영상 2단계 경고 F1 100% (흐림 89.5%) | 미변환 |
| [taehyeon_dinov2_regions](taehyeon_dinov2_regions/README.md) | 태현 | YuNet 세 부위 crop + DINOv2-Small 고정 특징 + EMA | YouTube 72구간 F1 91.11% | 1순위 (ONNX 묶음 있음) |
| [taehyeon_detr_glasses](taehyeon_detr_glasses/README.md) | 태현 | DETR ResNet-50 안경 위치·종류 + 2배 확대 입력 | 자체 정면 7구간 F1 100% | 미변환 |

평가 자료가 서로 달라서 위 숫자를 직접 비교하면 안 됩니다.
같은 YouTube 72구간에서는 DINOv2 91.11%, MobileCLIP 파인튜닝 51.85%였습니다 ([비교 문서](../docs/approach-comparison.md)).
