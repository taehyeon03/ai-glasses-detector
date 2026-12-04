#!/bin/bash
# After M4 retry4 (record fix) finishes: score it as its own frame log, rerun the
# overfitting diagnosis with W&B (ledger skips runs already sent), and rebuild the report.
# The retry2 frame log stays; it is the model whose record check failed.
set -x
A=/mnt/data/ai-glasses-research
R=$A/repo-dino-pooling-20261203
O=$A/overnight-20261204
P=$A/../ai-glasses-research-venv-qwen/bin/python
L=$A/model-comparison-20261203/frame-logs
Y=$A/clips11-eval-20261203/bundles/nano-daepil/yoloe-26n-seg.onnx
CAL=$A/clips11-eval-20261203/yoloe-eye-calibration-train.json
RUN=$A/runs/model-comparison-M4-20261203-retry4
export TMPDIR=$A/tmp WANDB_BASE_URL=https://api.wandb.ai
cd $R
until grep -q '"state": "\(completed\|failed\)"' $RUN/status.json; do sleep 60; done
grep -q '"completed"' $RUN/status.json && [ ! -s $L/M4r4-yolo11n-single-stage-retry4.csv ] && \
  PYTHONPATH=$R:$A/ml-mobileclip:$A/daepil-verified-20261203/deps taskset -c 0-5 $P -m tools.evaluation.score_comparison_frames --repo $R --model M4r4-yolo11n-single-stage-retry4 --runtime yolo --bundle $RUN \
    --yoloe $Y --calibration $CAL \
    --input validation:$A/mobile-views-v1 --input clips:$A/clips11-eval-20261203/clips11 \
    --input frames:$A/live-ordinary-raw-20261203/frames:$A/live-ordinary-raw-20261203/times.json:0:N1 \
    --device pc-5070ti-cpu --out $L/M4r4-yolo11n-single-stage-retry4.csv > $O/logs/score-M4r4.log 2>&1
$P -m tools.reporting.training_diagnostics --runs $(ls -d $A/runs/*2026120[234]*) \
  --out $A/training-diagnostics-20261204 --wandb default > $O/logs/training-diagnostics-after-M4r4.log 2>&1
$P -m tools.reporting.model_comparison_report --logs $L --out $A/model-comparison-20261203/report-20261204-final > $O/logs/report-final.log 2>&1
touch $O/m4-retry4-done
