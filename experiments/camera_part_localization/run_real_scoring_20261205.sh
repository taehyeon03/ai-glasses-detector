#!/bin/bash
# Score the real and generated evaluation frames with the camera-part pipeline alone (Z0), 2026-12-05.
# Same frame sets as the common standard: N0 and P1 (11 clips), N1, NV, generated videos (set and set-kcy).
# The synthetic test split is scored by run_label_all_20261205.sh (same pipeline, stored dataset geometry).
# NV is checked against its approved fingerprint before any model sees it; the clips are checked against
# their manifest hashes inside score_comparison_frames.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-camera-part-20261205
P=$A/../ai-glasses-research-venv-qwen/bin/python
OUT=$A/runs/camera-part-real-scoring-20261205
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
mkdir -p $OUT/frame-logs $OUT/generated-set $OUT/generated-kcy $OUT/nv
export TMPDIR=$A/tmp HF_HOME=$A/hf-home PYTHONPATH=$R
B=$A/clips11-eval-20261203/bundles/nano-mobilenet-crop-s44
NV=$A/nv-ordinary-validation-20261204
cd $R
(git rev-parse HEAD; git status --porcelain) > $OUT/git.txt 2>&1
date -Is > $OUT/started_at.txt
$P - <<PY || { echo "NV permission check failed" > $OUT/status.txt; exit 1; }
import hashlib
from pathlib import Path
from camera_glasses.data.source_permissions import assert_source
frames = sorted(Path('$NV/frames').glob('*.png'))
listing = ''.join(hashlib.sha256(f.read_bytes()).hexdigest() + '  ' + f.name + '\n' for f in frames)
digest = hashlib.sha256(listing.encode()).hexdigest()
print(len(frames), digest, assert_source(dict(case_id='nano-live-ordinary-nv-20261204', source_sha256=digest))['case_id'])
PY
ID=Z0-zero-shot-camera-parts
run() {  # out inputs...
  local out=$1; shift
  $P -m tools.evaluation.score_comparison_frames --repo $R --model $ID --runtime camera-parts --bundle $B "$@" \
    --device pc-5070ti-gpu --out $out/$ID.csv > $out/$ID.log 2>&1 || echo "$out failed" >> $OUT/failures.txt
}
run $OUT/frame-logs --input clips:$A/clips11-eval-20261203/clips11 --input frames:$A/live-ordinary-raw-20261203/frames:$A/live-ordinary-raw-20261203/times.json:0:N1
run $OUT/nv --input frames:$NV/frames:$NV/times.json:0:NV
run $OUT/generated-set --input clips:$A/generated-wearing-20261204/set
run $OUT/generated-kcy --input clips:$A/generated-wearing-20261204/set-kcy
date -Is > $OUT/finished_at.txt
echo finished
