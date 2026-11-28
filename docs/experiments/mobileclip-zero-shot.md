# MobileCLIP-S0 제로샷 검증

사전학습 모델이 안경 사진과 고정된 영문 설명의 유사도로 두 클래스를 구분할 수 있다는 가설을 합성 검증 이미지 1,500장으로 확인한다. 두 설명은 평가 전에 한 문장씩 고정했다. MobileCLIP-S0의 공식 전처리를 적용한 전체 사진을 입력한다. 카메라 안경 점수 0.5로 판정한다.

## 실행

```powershell
Set-Location C:\workspace\ai-glasses-zero-shot
$py = 'C:\workspace\ai-glasses-assets\envs\mobileclip-cu128\Scripts\python.exe'
& $py -m pip install 'git+https://github.com/apple-aiml-research/ml-mobileclip.git@48faa0fea4b08d74188b3841771aca6ff2c92852' 'matplotlib>=3.8' wandb
& $py -m scripts.evaluate_mobileclip_zero_shot --root 'C:\workspace\ai-glasses-assets' --wandb-offline
```

명령은 처리 이미지 수와 전체 수를 표시한다. 실행 폴더는 자산 폴더 아래 `runs`에 생성된다. `progress.jsonl`에는 배치별 처리 건수와 소요 시간이 남는다. `summary.json`에는 정확도, macro-F1, 일반 안경 오탐률, 카메라 안경 재현율과 혼동행렬이 저장된다. `validation-confusion.png`에서는 행이 실제 분류이고 열이 모델 판정이다.

`--wandb-offline`은 W&B 기록을 실행 폴더에 저장한다. 추후 온라인 대시보드가 필요하면 프로젝트와 공개 범위를 정한 뒤 해당 실행을 동기화할 수 있다.
