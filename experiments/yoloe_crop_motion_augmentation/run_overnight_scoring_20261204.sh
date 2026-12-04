#!/bin/bash
# Overnight CPU queue on the 5070ti (2026-12-04): export each finished run, then write one
# frame log per model in the format of 모델비교_실험계획_평가기준표.pdf.
# Seed choice uses validation macro-F1 only (ties: lower validation FPR). Test never picks a seed.
set -x
A=/mnt/data/ai-glasses-research
R=$A/repo-dino-pooling-20261203
O=$A/overnight-20261204
P=$A/../ai-glasses-research-venv-qwen/bin/python
L=$A/model-comparison-20261203/frame-logs
B=$O/bundles
Y=$A/clips11-eval-20261203/bundles/nano-daepil/yoloe-26n-seg.onnx
CAL=$A/clips11-eval-20261203/yoloe-eye-calibration-train.json
export TMPDIR=$A/tmp
mkdir -p $O/logs $B
cd $R

wait_done() {  # every status.json below the folder is completed or failed
  local files
  while true; do
    files=$(find "$1" -maxdepth 2 -name status.json 2>/dev/null)
    if [ -n "$files" ] && ! grep -L '"state": "\(completed\|failed\)"' $files | grep -q .; then return; fi
    sleep 60
  done
}
best_seed() {  # print the run folder with the best validation macro-F1
  $P - "$@" <<'PY'
import json, sys
from pathlib import Path
runs = [r for d in sys.argv[1:] for r in sorted(Path(d).glob('*-s*')) if (r / 'validation-final.json').exists()
        and '"completed"' in (r / 'status.json').read_text()]
key = lambda r: (json.loads((r / 'validation-final.json').read_text())['macro_f1'],
                 -json.loads((r / 'validation-final.json').read_text())['false_positive_rate'])
print(max(runs, key=key))
PY
}
score() {  # id, runtime, bundle
  [ -s $L/$1.csv ] && return
  PYTHONPATH=$R:$A/ml-mobileclip:$A/daepil-verified-20261203/deps taskset -c 0-5 $P -m tools.evaluation.score_comparison_frames --repo $R --model $1 --runtime $2 --bundle $3 \
    --yoloe $Y --calibration $CAL \
    --input validation:$A/mobile-views-v1 --input clips:$A/clips11-eval-20261203/clips11 \
    --input frames:$A/live-ordinary-raw-20261203/frames:$A/live-ordinary-raw-20261203/times.json:0:N1 \
    --device pc-5070ti-cpu --out $L/$1.csv > $O/logs/score-$1.log 2>&1
}
export_run() {  # kind, run, bundle, view cache, name
  [ -f $3/manifest.json ] && return
  if [ $1 = mobilenet ]; then
    $P -m tools.export.mobilenet --run $2 --view-cache $4 --output $3 --detector-source $A/mobile-views-v1 \
      --display-name "$5" --selection "best validation macro-F1 among the run's seeds" > $O/logs/export-$(basename $3).log 2>&1
  else
    $P -m tools.export.jetson_comparators --kind $1 --checkpoint $2/checkpoint.pt \
      --expected-sha256 $(sha256sum $2/checkpoint.pt | cut -d' ' -f1) --out $3 --detector-source $A/mobile-views-v1 \
      > $O/logs/export-$(basename $3).log 2>&1
  fi
}
one() {  # id, kind, runtime, view cache, name, run folders...
  local id=$1 kind=$2 runtime=$3 cache=$4 name=$5; shift 5
  for d in "$@"; do wait_done $d; done
  local run=$(best_seed "$@")
  [ -n "$run" ] || return
  echo "$id <- $run" >> $O/selected-runs.txt
  export_run $kind $run $B/$id $cache "$name" && score $id $runtime $B/$id
}

V=$A/mobile-views-v1; VY=$A/mobile-views-yoloe-v1; RU=$A/runs
# Model comparison runs that need no export: the run folder is the bundle.
wait_done $RU/model-comparison-M5-20261203; score M5-mobileclip-full-image clip $RU/model-comparison-M5-20261203
score M0r-yoloe-mobileclip-reproduced clip $RU/model-comparison-M0r-20261203
wait_done $RU/model-comparison-M6_zero_shot-20261203-retry2; score M6z-yoloe-clip-b32-zero-shot clip $RU/model-comparison-M6_zero_shot-20261203-retry2
wait_done $RU/model-comparison-M6-20261203; score M6-yoloe-clip-b32 clip $RU/model-comparison-M6-20261203
wait_done $RU/model-comparison-M4-20261203-retry2; score M4-yolo11n-single-stage yolo $RU/model-comparison-M4-20261203-retry2
# Single-change runs: motion augmentation (YuNet crop) and YOLOE geometry (no new augmentation).
one A1-mobilenet-motion-aug mobilenet nano $V "MobileNet / motion augmentation" $RU/detector-motion-augmentation-mobilenet-20261203 $RU/detector-motion-augmentation-mobilenet-seeds-20261204
one Y1-mobilenet-yoloe-geometry mobilenet yoloe-crop $VY "MobileNet / YOLOE geometry" $RU/yoloe-geometry-training-mobilenet-20261203 $RU/yoloe-geometry-training-mobilenet-seeds-20261204
one C1-mobilenet-yoloe-motion-aug mobilenet yoloe-crop $VY "MobileNet / YOLOE crop + motion augmentation" $RU/yoloe-crop-motion-augmentation-mobilenet-20261204
one A3-dino-motion-aug dino nano $V "DINO / motion augmentation" $RU/detector-motion-augmentation-dino-20261203-retry1 $RU/detector-motion-augmentation-dino-seeds-20261204
one Y3-dino-yoloe-geometry dino yoloe-crop $VY "DINO / YOLOE geometry" $RU/yoloe-geometry-training-dino-20261203 $RU/yoloe-geometry-training-dino-seeds-20261204
one C3-dino-yoloe-motion-aug dino yoloe-crop $VY "DINO / YOLOE crop + motion augmentation" $RU/yoloe-crop-motion-augmentation-dino-20261204
# DETR scoring takes about two hours per model on the CPU.
one Y2-detr-yoloe-geometry detr yoloe-crop $VY "DETR / YOLOE geometry" $RU/yoloe-geometry-training-detr-20261203
one C2-detr-yoloe-motion-aug detr yoloe-crop $VY "DETR / YOLOE crop + motion augmentation" $RU/yoloe-crop-motion-augmentation-detr-20261204
one A2-detr-motion-aug detr nano $V "DETR / motion augmentation" $RU/detector-motion-augmentation-detr-20261203

$P -m tools.reporting.model_comparison_report --logs $L --out $A/model-comparison-20261203/report-20261204 > $O/logs/report.log 2>&1
$P -m pytest -q tests > $O/logs/pytest.log 2>&1
touch $O/scoring-done
