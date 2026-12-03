# 공개 수치 기록의 범위

개발과 확인 및 실제 개발 자료를 분리해서 보존한다.
이 기록을 새로운 독립 실제 제품 평가라고 해석하지 않는다.

| 폴더 | 내용 | 실제 실행 ID |
| --- | --- | --- |
| development | 합성 개발 1,410장. 최초 집계와 특징 추출 provenance 및 설정. | product-disjoint-appearance-20261203 / product-disjoint-appearance-analysis-20261203 |
| confirmation | 고정한 확인 1,498장. 집계와 당시 proof-assessment. | product-disjoint-appearance-confirmation-20261203 / product-disjoint-appearance-confirmation-analysis-20261203 |
| real_confirmation | 실제 개발 27장. 이전 모델 10개의 집계와 숫자 기록. | fixed-owned-appearance-confirmation-20261203 / fixed-owned-appearance-confirmation-analysis-20261203 |
| matched_real | 같은 실제 27장. 제품 분리 모델 15개를 모두 적용한 집계. | matched-real-probe-features-20261203 / matched-real-probes-analysis-20261203 |

각 `predictions.tar.gz`는 해당 집계기의 원래 `predictions.jsonl`만 포함한다.
`comparison.json`의 predictions_sha256과 해제한 파일의 SHA-256을 대조할 수 있다.
`real_confirmation/numeric_records`는 기존 실제 입력 특성 실행의 숫자 기록이다.
그 예측은 `predictions.jsonl.gz`로 압축했고 압축 전후의 바이트 동일성을 검사했다.
원본 설정은 `input-config.json`에 보존했다.
복사한 JSON과 당시 명령 및 경로를 재작성하지 않았다.

provenance에 적힌 Git SHA는 당시 dirty 상태의 기준 커밋이다.
당시 소스 해시와 비공개 실행 폴더의 source-snapshot이 실제 실행 코드를 식별한다.
후속 검사와 리포터 변경을 당시 실행에 사용한 것처럼 기록하지 않는다.
현재 저장소의 재현 코드는 원본 데이터와 체크포인트가 있는 환경에서 실행한다.

```
python -m tools.experiments.validate_run /path/to/feature-run
python -m tools.reporting.product_disjoint_appearance --features /path/to/feature-run --output /path/to/new-report
python -m tools.reporting.owned_appearance_confirmation --run /path/to/real-run --output /path/to/new-real-report
python -m tools.reporting.matched_real_probes --features /path/to/matched-real-feature-run --training /path/to/training-run --output /path/to/new-matched-report
```

최초 개발 집계는 AUC 대비 구간을 추가하기 전의 기록이다.
현재 집계기는 BA와 AUC의 비교 가족 크기를 최소 12로 둔다.
기존 개발 결과를 새 코드의 출력으로 덮어쓰지 않았다.
확인 집계는 BA 여섯 대비와 AUC 여섯 대비를 보정한 기록이다.
현재 명령의 재집계는 저장 특징의 검증이며 새로운 확인 자료의 수집이나 모델 선택을 뜻하지 않는다.

`proof-assessment.json`은 당시 이전 실제 모델을 사용한 검토다.
`real_models_same_as_product_disjoint_probes`가 false인 이유도 그 때문이다.
그 후 같은 가중치의 점검을 `matched_real`에 별도로 추가했다.
이 후속 자료도 물리적 카메라 정답이나 독립 제품 평가를 제공하지 않는다.
`commit_authorized_by_proof_gate`는 당시 증명 게이트의 결과다.
현재 공개는 그 게이트 통과가 아니라 사용자의 별도 main 반영 요청에 따른 것이다.

원본 매체와 체크포인트 및 역변환 가능한 특징 배열은 포함하지 않는다.
수치 파일의 비공개 원본 경로는 출처 기록이지 입력 파일의 공개가 아니다.
모든 원래 분모와 제외 및 실패 기록은 각 실행의 JSON과 실험 README에 유지한다.
