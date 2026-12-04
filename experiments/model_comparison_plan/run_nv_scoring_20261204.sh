#!/bin/bash
# Score every compared model on NV, the 1000 Nano ordinary-glasses frames recorded on 2026-12-04 for τ calibration.
# NV only sets τ (evaluation_standard.md section 1.7). It is never a test set.
# The frame set is checked against its approved fingerprint before any model sees it.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-dino-pooling-20261203; RU=$A/runs; O=$A/overnight-20261204
P=$A/../ai-glasses-research-venv-qwen/bin/python
NV=$A/nv-ordinary-validation-20261204
OUT=$RU/nv-scoring-20261204/frame-logs
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
mkdir -p $OUT
Y=$A/clips11-eval-20261203/bundles/nano-daepil/yoloe-26n-seg.onnx; CAL=$A/clips11-eval-20261203/yoloe-eye-calibration-train.json
CB=$A/clips11-eval-20261203/bundles
export TMPDIR=$A/tmp HF_HUB_OFFLINE=1 PYTHONPATH=$R:$A/ml-mobileclip:$A/daepil-verified-20261203/deps
cd $R
(git rev-parse HEAD; git status --porcelain) > $OUT/../git.txt 2>&1
date -Is > $OUT/../started_at.txt
$P - <<EOF || { echo "NV permission check failed" > $OUT/../status.txt; exit 1; }
import hashlib
from pathlib import Path
from camera_glasses.data.source_permissions import assert_source
frames = sorted(Path('$NV/frames').glob('*.png'))
listing = ''.join(hashlib.sha256(f.read_bytes()).hexdigest() + '  ' + f.name + '\n' for f in frames)
digest = hashlib.sha256(listing.encode()).hexdigest()
print(len(frames), digest, assert_source(dict(case_id='nano-live-ordinary-nv-20261204', source_sha256=digest))['case_id'])
EOF
IN="--input frames:$NV/frames:$NV/times.json:0:NV"
score() {  # cores id runtime bundle
  PYTHONPATH=$PYTHONPATH taskset -c $1 $P -m tools.evaluation.score_comparison_frames --repo $R --model $2 --runtime $3 --bundle $4 \
    --yoloe $Y --calibration $CAL $IN --device pc-5070ti-cpu --out $OUT/$2.csv > $OUT/$2.log 2>&1 || echo "$2 failed" >> $OUT/failures.txt
}
lane1() {
  score 0-5 M0-yoloe-mobileclip daepil $CB/nano-daepil
  score 0-5 M1-mobilenet-crop-s44 nano $CB/nano-mobilenet-crop-s44
  score 0-5 M0r-yoloe-mobileclip-reproduced clip $RU/model-comparison-M0r-20261203
  score 0-5 M5-mobileclip-full-image clip $RU/model-comparison-M5-20261203
  score 0-5 M6z-yoloe-clip-b32-zero-shot clip $RU/model-comparison-M6_zero_shot-20261203-retry2
  score 0-5 M6-yoloe-clip-b32 clip $RU/model-comparison-M6-20261203
  score 0-5 M4r4-yolo11n-single-stage-retry4 yolo $RU/model-comparison-M4-20261203-retry4
  score 0-5 A1-mobilenet-motion-aug nano $O/bundles/A1-mobilenet-motion-aug
  score 0-5 Y1-mobilenet-yoloe-geometry yoloe-crop $O/bundles/Y1-mobilenet-yoloe-geometry
  score 0-5 C1-mobilenet-yoloe-motion-aug yoloe-crop $O/bundles/C1-mobilenet-yoloe-motion-aug
}
lane2() {
  score 6-11 M3-dino-max-s42 nano $CB/nano-dino-max-s42
  score 6-11 A3-dino-motion-aug nano $O/bundles/A3-dino-motion-aug
  score 6-11 Y3-dino-yoloe-geometry yoloe-crop $O/bundles/Y3-dino-yoloe-geometry
  score 6-11 C3-dino-yoloe-motion-aug yoloe-crop $O/bundles/C3-dino-yoloe-motion-aug
  score 6-11 M2-detr-wide-roi-s42 nano $CB/nano-detr-wide-roi-s42
  score 6-11 C2-detr-yoloe-motion-aug yoloe-crop $O/bundles/C2-detr-yoloe-motion-aug
  score 6-11 Y2-detr-yoloe-geometry yoloe-crop $O/bundles/Y2-detr-yoloe-geometry
  score 6-11 A2-detr-motion-aug nano $O/bundles/A2-detr-motion-aug
}
lane1 & lane2 & wait
date -Is > $OUT/../finished_at.txt
echo finished
