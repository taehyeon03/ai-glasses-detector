# YOLOE 안경 영역과 전체 사진 비교

안경 주변 영역을 입력하면 사전학습 MobileCLIP-S0가 카메라 안경과 일반 안경을 더 잘 구분할 수 있다는 가설을 확인한다. 기존 검증 이미지 1,500장과 같은 가중치, 영문 설명, 판정 기준 0.50을 사용한다. 기준 실행은 `mobileclip-zero-shot-20261128T063715144918Z`다.

YOLOE-26n에 `eyeglasses`를 입력하고 신뢰도 0.15 이상 검출 중 점수가 가장 높은 상자를 사용한다. 원본 사진을 상자 중심 기준으로 정사각형으로 자를 때 가장 긴 변에 20%의 여유를 둔다. 검출 결과는 자동 추정이며, 추정 상자와 실제로 자른 좌표를 따로 기록한다.

전체 1,500장의 지표에는 검출 실패 시 원본을 입력하는 동작을 포함한다. 검출 성공 건수를 클래스마다 집계한다. 같은 사진에서 검출이 성공한 경우의 전체 사진 점수와 영역 점수도 따로 비교한다. 검증 오탐 상한 1%, 5%, 10%에서 탐지율을 함께 본다.

## 실행

```powershell
Set-Location C:\workspace\ai-glasses-crops
$py = 'C:\workspace\ai-glasses-assets\envs\mobileclip-cu128\Scripts\python.exe'
$assets = 'C:\workspace\ai-glasses-assets'
& $py -m pip install 'ultralytics==8.4.220'
& $py -m scripts.prepare_yoloe_crops --root $assets --smoke
& $py -m scripts.prepare_yoloe_crops --root $assets
```

처음 텍스트 프롬프트를 설정할 때 인터넷 연결이 필요하다. 학습 이미지 4장을 확인하는 `--smoke` 실행에서 프롬프트 임베딩을 저장한다. 검증용 실행이 출력한 `Crop run` 경로 아래에 `crop-manifest.json`이 있다.

```powershell
$manifest = '검증용 Crop run 경로\crop-manifest.json'
$baseline = Join-Path $assets 'runs\mobileclip-zero-shot-20261128T063715144918Z'
& $py -m scripts.evaluate_mobileclip_zero_shot --root $assets --roi-manifest $manifest --whole-baseline $baseline --wandb-offline
```

실행 폴더의 `validation-roi-comparison.json`에서 클래스별 검출률과 검출에 성공한 같은 사진의 AUC 비교를 본다. W&B 온라인 실행에는 `--wandb-offline` 대신 `--wandb-project ENTITY/PROJECT`를 사용한다. 잘라낸 원본 이미지와 이미지별 판정 점수는 로컬에 보관한다.

## 2026년 11월 28일 결과

`yoloe-crops-validation-20261128T071920615407Z`에서 일반 안경 687/750장과 카메라 안경 718/750장의 영역을 검출했다. 나머지 95장은 원본 사진으로 평가했다.

| 입력 | 정확도 | 카메라 안경 재현율 (기준 0.50) | 일반 안경 오탐률 (기준 0.50) | 오탐률 5% 이하의 카메라 안경 재현율 |
| --- | ---: | ---: | ---: | ---: |
| 전체 사진 | 54.07% | 8.67% | 0.53% | 19.47% |
| YOLOE 영역과 실패 시 원본 | 60.87% | 23.20% | 1.47% | 45.07% |

검출에 성공한 같은 1,405장에서는 ROC-AUC가 전체 사진 0.769에서 안경 영역 0.916으로 올랐다. 전체 1,500장의 ROC-AUC는 0.756에서 0.903으로 올랐다. 두 실행의 검증 샘플 ID가 일치하고 개별 예측에서 다시 집계한 행렬도 요약과 일치했다.

영역 입력 평가 실행은 `mobileclip-zero-shot-roi-20261128T072210313312Z`다. 코드 기준 커밋은 `40b33cc`다. W&B 기록은 해당 실행 폴더에 오프라인으로 남았다.
