#!/bin/bash
# Train the light camera-part detector (YOLO11n, glasses crop 416) and score the common frame sets with it.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-camera-part-20261205
P=$A/../ai-glasses-research-venv-qwen/bin/python
RUN=$A/runs/camera-part-yolo11n-20261205
OUT=$A/runs/camera-part-yolo11n-scoring-20261205
export TMPDIR=$A/tmp PYTHONPATH=$R:$A/daepil-verified-20261203/deps
cd $R
$P -m camera_glasses.training.camera_part_yolo --config configs/experiments/camera_part_yolo.json --runs $RUN || exit 1
$P -m tools.experiments.validate_run $RUN
if [ -e "$OUT" ]; then echo "$OUT exists" >&2; exit 1; fi
mkdir -p $OUT/frame-logs $OUT/nv $OUT/generated-set $OUT/generated-kcy
NV=$A/nv-ordinary-validation-20261204
$P - <<PY || { echo "NV permission check failed" > $OUT/status.txt; exit 1; }
import hashlib
from pathlib import Path
from camera_glasses.data.source_permissions import assert_source
frames = sorted(Path('$NV/frames').glob('*.png'))
listing = ''.join(hashlib.sha256(f.read_bytes()).hexdigest() + '  ' + f.name + '\n' for f in frames)
print(assert_source(dict(case_id='nano-live-ordinary-nv-20261204', source_sha256=hashlib.sha256(listing.encode()).hexdigest()))['case_id'])
PY
Y=$A/clips11-eval-20261203/bundles/nano-mobilenet-crop-s44/face_detection_yunet_2023mar.onnx
ID=P1-camera-part-yolo11n
run() { local out=$1; shift
  $P -m tools.evaluation.score_comparison_frames --repo $R --model $ID --runtime camera-part-yolo --bundle $RUN --yunet $Y "$@" \
    --device pc-5070ti-cpu --out $out/$ID.csv > $out/$ID.log 2>&1 || echo "$out failed" >> $OUT/failures.txt; }
run $OUT/frame-logs --input validation:$A/mobile-views-v1 --input clips:$A/clips11-eval-20261203/clips11 --input frames:$A/live-ordinary-raw-20261203/frames:$A/live-ordinary-raw-20261203/times.json:0:N1
run $OUT/nv --input frames:$NV/frames:$NV/times.json:0:NV
run $OUT/generated-set --input clips:$A/generated-wearing-20261204/set
run $OUT/generated-kcy --input clips:$A/generated-wearing-20261204/set-kcy
echo finished
