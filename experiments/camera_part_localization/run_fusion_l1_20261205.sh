#!/bin/bash
# Support rules of the light camera-part detector L1 (YOLO11n on the glasses crop) on the leading models.
# L1 frame logs carry the model name P1-camera-part-yolo11n from the scoring run; the report calls it L1
# so that it is not confused with the real camera-glasses set P1.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-camera-part-20261205
P=$A/../ai-glasses-research-venv-qwen/bin/python
OUT=$A/runs/camera-part-fusion-l1-20261205
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
mkdir -p $OUT/inputs/L1
export PYTHONPATH=$R
cd $R
(git rev-parse HEAD; git status --porcelain) > $OUT/git.txt 2>&1
date -Is > $OUT/started_at.txt
S=$A/runs/camera-part-yolo11n-scoring-20261205; ID=P1-camera-part-yolo11n
cp $S/frame-logs/$ID.csv $OUT/inputs/L1/comparison.csv
cp $S/nv/$ID.csv $OUT/inputs/L1/nv.csv
cp $S/generated-set/$ID.csv $OUT/inputs/L1/generated-set.csv
cp $S/generated-kcy/$ID.csv $OUT/inputs/L1/generated-kcy.csv
$P -c "
import json
from tools.reporting.assemble_fusion_inputs import test_log
rows = json.load(open('$A/mobile-views-v1/metadata.json'))['rows']
test_log('$A/runs/camera-part-yolo11n-20261205/test-predictions.jsonl', rows, 'L1', '$OUT/inputs/L1/synthetic-test.csv')
" || exit 1
$P -m tools.reporting.assemble_fusion_inputs --root $A --common experiments/model_comparison_plan/results/common-standard-20261204.json \
  --metadata $A/mobile-views-v1/metadata.json --models M4 M6 M1 M0r A1 --out $OUT/inputs/base || exit 1
$P -m tools.reporting.part_support_fusion --part L1=$OUT/inputs/L1 \
  --base M4=$OUT/inputs/base/M4 M6=$OUT/inputs/base/M6 M1=$OUT/inputs/base/M1 M0r=$OUT/inputs/base/M0r A1=$OUT/inputs/base/A1 \
  --manifest data_manifests/video/generated_wearing_20261204.json --out $OUT/fusion.json || exit 1
date -Is > $OUT/finished_at.txt
echo finished
