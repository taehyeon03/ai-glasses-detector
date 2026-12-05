#!/bin/bash
# Label camera parts on all 10,000 images (both labels, all splits) with the fixed 2026-12-05 pipeline:
# zero-shot proposals -> two-detector agreement -> CLIP part check -> left/right/centre zone prior (max 2 parts).
# 2026-12-05: the first run stopped at the zone step because zone-shape/ did not exist for the summary redirect;
# the zone step was then run again by hand with the same arguments (mkdir added here).
# Labels are automatic estimates. Ordinary-glasses rows measure the false-part rate of the labelling.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-camera-part-20261205
P=$A/../ai-glasses-research-venv-qwen/bin/python
RUN=$A/runs/camera-part-labels-all-20261205
export TMPDIR=$A/tmp HF_HOME=$A/hf-home PYTHONPATH=$R
cd $R
$P -m tools.annotation.propose_camera_parts --config configs/experiments/camera_part_labels_all.json --out $RUN || exit 1
$P -m tools.annotation.agree_camera_parts --proposals $RUN/proposals.jsonl --metadata $A/mobile-views-v1/metadata.json --out $RUN/agreement || exit 1
$P -m tools.annotation.filter_camera_parts --agreed $RUN/agreement/agreed.jsonl --proposals $RUN/proposals.jsonl --metadata $A/mobile-views-v1/metadata.json --out $RUN/clip-filter || exit 1
mkdir -p $RUN/zone-shape && $P -m tools.annotation.zone_camera_parts --filtered $RUN/clip-filter/filtered.jsonl --metadata $A/mobile-views-v1/metadata.json \
  --candidates all_agreed --max-depth 0.9 --max-tall 1.3 --max-wide-side 1.6 --out $RUN/zone-shape/zoned.jsonl --sheets $RUN/zone-shape/sheets --sheet-images 96 \
  > $RUN/zone-shape/summary.json || exit 1
echo finished
