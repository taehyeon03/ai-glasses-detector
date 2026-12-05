#!/bin/bash
# Support rules (OR, AND, threshold shift) of the zero-shot camera-part pipeline Z0 on the leading models.
# Z0 is too slow for the Nano; this run shows how much the part evidence can add before the light detector.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-camera-part-20261205
P=$A/../ai-glasses-research-venv-qwen/bin/python
OUT=$A/runs/camera-part-fusion-z0-20261205-retry1  # the first run failed in the shift rule (None threshold); kept
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
mkdir -p $OUT/inputs/Z0
export PYTHONPATH=$R
cd $R
(git rev-parse HEAD; git status --porcelain) > $OUT/git.txt 2>&1
date -Is > $OUT/started_at.txt
L=$A/runs/camera-part-labels-all-20261205/synthetic-frame-log.csv; S=$A/runs/camera-part-real-scoring-20261205
{ grep -v ',test,' $L; tail -n +2 $S/frame-logs/Z0-zero-shot-camera-parts.csv; } > $OUT/inputs/Z0/comparison.csv
{ head -1 $L; grep ',test,' $L; } > $OUT/inputs/Z0/synthetic-test.csv
cp $S/nv/Z0-zero-shot-camera-parts.csv $OUT/inputs/Z0/nv.csv
cp $S/generated-set/Z0-zero-shot-camera-parts.csv $OUT/inputs/Z0/generated-set.csv
cp $S/generated-kcy/Z0-zero-shot-camera-parts.csv $OUT/inputs/Z0/generated-kcy.csv
$P -m tools.reporting.assemble_fusion_inputs --root $A --common experiments/model_comparison_plan/results/common-standard-20261204.json \
  --metadata $A/mobile-views-v1/metadata.json --models M4 M6 M1 M0r A1 --out $OUT/inputs/base || exit 1
$P -m tools.reporting.part_support_fusion --part Z0=$OUT/inputs/Z0 \
  --base M4=$OUT/inputs/base/M4 M6=$OUT/inputs/base/M6 M1=$OUT/inputs/base/M1 M0r=$OUT/inputs/base/M0r A1=$OUT/inputs/base/A1 \
  --manifest data_manifests/video/generated_wearing_20261204.json --out $OUT/fusion.json || exit 1
date -Is > $OUT/finished_at.txt
echo finished
