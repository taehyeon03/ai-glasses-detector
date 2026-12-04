#!/bin/bash
# Seed repeats of the three leading candidates (M0r, M4, M6) on the 5070ti, 2026-12-04.
# Only the seed changes (42 to 43 and 44); data, split, recipe and epochs stay as in the 2026-12-03 runs.
# Each run is trained, then scored on the same frames as the common standard:
#   synthetic validation, the 11 real clips (N0, P1), N1 and the generated wearing videos (set and set-kcy).
# Failed runs stay in runs/; a run that already has status completed is not trained again.
set -x
A=/mnt/data/ai-glasses-research; R=$A/repo-dino-pooling-20261203; RU=$A/runs
P=$A/../ai-glasses-research-venv-qwen/bin/python
OUT=$RU/model-comparison-seed-repeat-20261204; mkdir -p $OUT/frame-logs $OUT/generated-set $OUT/generated-kcy
export TMPDIR=$A/tmp HF_HUB_OFFLINE=1 PYTHONPATH=$R:$A/ml-mobileclip:$A/daepil-verified-20261203/deps
Y=$A/clips11-eval-20261203/bundles/nano-daepil/yoloe-26n-seg.onnx; CAL=$A/clips11-eval-20261203/yoloe-eye-calibration-train.json
IN="--input validation:$A/mobile-views-v1 --input clips:$A/clips11-eval-20261203/clips11 --input frames:$A/live-ordinary-raw-20261203/frames:$A/live-ordinary-raw-20261203/times.json:0:N1"
cd $R
git rev-parse HEAD > $OUT/git-commit.txt 2>&1; git status --porcelain > $OUT/git-status.txt 2>&1
date -Is > $OUT/started_at.txt

score() {  # id runtime run_dir
  local id=$1 rt=$2 run=$3
  taskset -c 0-9 $P -m tools.evaluation.score_comparison_frames --repo $R --model $id --runtime $rt --bundle $run --yoloe $Y --calibration $CAL \
    $IN --device pc-5070ti-cpu --out $OUT/frame-logs/$id.csv > $OUT/frame-logs/$id.log 2>&1 || echo "$id comparison failed" >> $OUT/failures.txt
  for s in set set-kcy; do
    d=$OUT/generated-${s#set-}; [ $s = set ] && d=$OUT/generated-set
    taskset -c 0-9 $P -m tools.evaluation.score_comparison_frames --repo $R --model $id --runtime $rt --bundle $run --yoloe $Y --calibration $CAL \
      --input clips:$A/generated-wearing-20261204/$s --device pc-5070ti-cpu --out $d/$id.csv > $d/$id.log 2>&1 || echo "$id $s failed" >> $OUT/failures.txt
  done
}
done_run() { grep -q '"completed"' $1/status.json 2>/dev/null; }

for s in 43 44; do
  for k in M0r M6; do
    run=$RU/model-comparison-$k-seed$s-20261204
    done_run $run || $P -m camera_glasses.training.clip_view_comparison --config configs/experiments/model_comparison_seed_repeat_${k}_s$s.json --runs $run \
      > $OUT/train-$k-s$s.log 2>&1 || echo "$k s$s training failed" >> $OUT/failures.txt
    done_run $run && score $k-s$s clip $run &
  done
done
for s in 43 44; do
  run=$RU/model-comparison-M4-seed$s-20261204
  (cd $A/model-comparison-20261203 && done_run $run || $P -m camera_glasses.training.single_stage_yolo \
    --config $R/configs/experiments/model_comparison_seed_repeat_M4_s$s.json --runs $run > $OUT/train-M4-s$s.log 2>&1) \
    || echo "M4 s$s training failed" >> $OUT/failures.txt
  done_run $run && score M4-s$s yolo $run &
done
wait
date -Is > $OUT/finished_at.txt
echo finished
