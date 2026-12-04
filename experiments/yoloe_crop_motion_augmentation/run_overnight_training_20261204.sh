#!/bin/bash
# Overnight GPU queue on the 5070ti (2026-12-04). Each command keeps going when one run fails;
# failed runs stay in their folders, as AGENTS.md requires.
set -x
A=/mnt/data/ai-glasses-research
R=$A/repo-dino-pooling-20261203
O=$A/overnight-20261204
P=$A/../ai-glasses-research-venv-qwen/bin/python
export TMPDIR=$A/tmp WANDB_BASE_URL=https://api.wandb.ai
mkdir -p $O/logs
cd $R

train() {  # config name, run folder name
  HF_HUB_OFFLINE=1 $P -m camera_glasses.training.detector_motion_augmentation \
    --config configs/experiments/$1.json --runs $A/runs/$2 > $O/logs/$2.log 2>&1
}
clip() {
  HF_HUB_OFFLINE=1 $P -m camera_glasses.training.clip_view_comparison \
    --config configs/experiments/$1.json --runs $A/runs/$2 > $O/logs/$2.log 2>&1
}

# 1. Model comparison runs that failed earlier tonight (code fixed; earlier folders kept).
clip model_comparison_M6_zero_shot model-comparison-M6_zero_shot-20261203-retry2
clip model_comparison_M6 model-comparison-M6-20261203
(cd $O && PYTHONPATH=$R:$A/daepil-verified-20261203/deps $P -m camera_glasses.training.single_stage_yolo \
   --config $R/configs/experiments/model_comparison_M4.json --runs $A/runs/model-comparison-M4-20261203-retry2 \
   > $O/logs/model-comparison-M4-20261203-retry2.log 2>&1)

# 2. YOLOE crop and motion augmentation together, as in 대필's M0 recipe.
train yoloe_crop_motion_augmentation_mobilenet yoloe-crop-motion-augmentation-mobilenet-20261204
train yoloe_crop_motion_augmentation_dino yoloe-crop-motion-augmentation-dino-20261204

# 3. Extra seeds for the single-change runs, to size seed noise.
train yoloe_geometry_training_mobilenet_seeds yoloe-geometry-training-mobilenet-seeds-20261204
train yoloe_geometry_training_dino_seeds yoloe-geometry-training-dino-seeds-20261204
train detector_motion_augmentation_mobilenet_seeds detector-motion-augmentation-mobilenet-seeds-20261204
train detector_motion_augmentation_dino_seeds detector-motion-augmentation-dino-seeds-20261204

# 4. DETR is the slowest (about 20 minutes per epoch), so it runs last.
train yoloe_crop_motion_augmentation_detr yoloe-crop-motion-augmentation-detr-20261204

# 5. Over- and underfitting verdicts for every run of 2026-12-02..04, mirrored to W&B.
$P -m tools.reporting.training_diagnostics --runs $(ls -d $A/runs/*2026120[234]*) \
  --out $A/training-diagnostics-20261204 --wandb default > $O/logs/training-diagnostics.log 2>&1
touch $O/training-done
