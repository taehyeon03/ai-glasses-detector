# MobileCLIP-S0 제로샷 검증

사전학습 모델이 안경 사진과 고정된 영문 설명의 유사도로 두 클래스를 구분할 수 있다는 가설을 합성 검증 이미지 1,500장으로 확인한다. 두 설명은 평가 전에 한 문장씩 고정했다. MobileCLIP-S0의 공식 전처리를 적용한 전체 사진을 입력한다. 카메라 안경 점수 0.5로 판정한다.

## 실행

```powershell
Set-Location C:\workspace\ai-glasses-zero-shot
$py = 'C:\workspace\ai-glasses-assets\envs\mobileclip-cu128\Scripts\python.exe'
& $py -m pip install 'git+https://github.com/apple-aiml-research/ml-mobileclip.git@48faa0fea4b08d74188b3841771aca6ff2c92852' 'matplotlib>=3.8' 'scikit-learn>=1.4' wandb
& $py -m scripts.evaluate_mobileclip_zero_shot --root 'C:\workspace\ai-glasses-assets' --wandb-offline
```

명령은 처리 이미지 수와 전체 수를 표시한다. 실행 폴더는 자산 폴더 아래 `runs`에 생성된다. `progress.jsonl`에는 배치별 처리 건수와 소요 시간이 남는다. `summary.json`에는 정확도, macro-F1, 일반 안경 오탐률, 카메라 안경 재현율과 혼동행렬이 저장된다. `validation-confusion.png`에서는 행이 실제 분류이고 열이 모델 판정이다.

## 진행률 보기

평가와 별도의 PowerShell에서 다음 명령을 실행하고 `http://127.0.0.1:8765/`를 연다. 화면은 처리한 이미지 수와 누적 혼동 행렬을 1초마다 불러온다. 실행 목록에서 이전 결과도 열 수 있다.

```powershell
Set-Location C:\workspace\ai-glasses-zero-shot
$py = 'C:\workspace\ai-glasses-assets\envs\mobileclip-cu128\Scripts\python.exe'
& $py -m scripts.serve_eval_dashboard --root 'C:\workspace\ai-glasses-assets'
```

W&B를 쓸 경우 `--wandb-offline`은 로컬에 기록한다. W&B에 로그인한 뒤 준비된 비공개 프로젝트를 대상으로 `--wandb-project ENTITY/PROJECT`를 넣으면 진행률, 혼동 행렬 각 칸의 누적 건수, 최종 지표와 혼동 행렬 표를 전송한다. 원본 이미지, 개별 예측, 가중치는 로컬에 둔다.

## 판정 점수 진단

`validation/score_diagnostics`에서 클래스별 점수 분포와 오탐률에 따른 카메라 안경 탐지율을 본다. `validation/operating_points`에는 현재 판정 기준과 검증 오탐률 상한 1%, 5%, 10%에서의 탐지 건수를 기록한다. 대안 기준은 같은 검증 세트에서 고른 참고용 수치다. 기존 실행의 저장된 예측으로 진단 그림과 JSON만 생성하려면 `& $py -m scripts.analyze_mobileclip_scores RUN_DIRECTORY`를 실행한다.
