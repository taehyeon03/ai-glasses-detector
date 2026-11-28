# MobileCLIP-S0 전체 사진 파인튜닝 첫 실행

사전학습한 이미지 인코더를 학습 이미지 7,000장으로 한 epoch 업데이트하면 전체 사진 제로샷 기준 성능이 개선되는지 확인한다. 기존 검증 이미지 1,500장과 동일한 영문 프롬프트, 공식 이미지 전처리, 판정 기준 0.50을 사용한다. 학습의 효과를 확인하기 위해 이 실행은 전체 사진을 입력한다. 안경 영역의 효과는 별도의 제로샷 비교에서 기록한다.

텍스트 인코더와 유사도 점수의 스케일을 고정한다. 이미지 인코더를 AdamW로 업데이트한다. 배치 크기는 24, 학습률은 0.00003, seed는 42다. 학습은 bfloat16 혼합 정밀도로 수행하고 검증은 FP32로 수행한다. 최종 테스트 세트는 모델과 판정 기준을 확정한 뒤 평가한다.

```powershell
Set-Location C:\workspace\ai-glasses-finetune
$py = 'C:\workspace\ai-glasses-assets\envs\mobileclip-cu128\Scripts\python.exe'
& $py -m scripts.train_mobileclip_pilot --root 'C:\workspace\ai-glasses-assets' --wandb-offline
```

학습 진행은 `progress.jsonl`, 각 분할의 최종 지표는 `metrics.jsonl`에서 확인한다. 검증에서 혼동 행렬과 오탐 상한별 탐지율을 기록한다. PyTorch가 측정한 노트북 GPU 최대 할당·예약 메모리를 요약에 저장한다. 체크포인트와 개별 예측은 로컬에 보관한다.
