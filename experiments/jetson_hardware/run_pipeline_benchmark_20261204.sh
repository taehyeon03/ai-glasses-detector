#!/bin/bash
# Measure every candidate pipeline on the Jetson Nano with the camera service stopped (2026-12-04).
# Run as root once: sudo bash run_pipeline_benchmark_20261204.sh
# Each model runs in its own process as jetson-nano, on the same 100 permitted N1 frames, with ONNX Runtime on the CPU.
# The camera service is started again at the end, also when a model fails.
set -u
B=/home/jetson-nano/camera-glasses/bench-20261204
RUN=nano-pipeline-benchmark-20261204
OUT=$B/results/$RUN
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
install -d -o jetson-nano -g jetson-nano "$OUT"
restart() { systemctl start camera-glasses.service; echo "service: $(systemctl is-active camera-glasses.service)" >> "$OUT/run.log"; }
trap restart EXIT
{
  echo "started $(date -Iseconds)"
  echo "command: sudo bash $0"
  echo "code sha256:"; (cd $B/code && find hw pipeline -name '*.py' | sort | xargs sha256sum)
} > "$OUT/run.log"
systemctl stop camera-glasses.service
echo "service stopped: $(systemctl is-active camera-glasses.service)" >> "$OUT/run.log"
sleep 30
free -m > "$OUT/memory-after-service-stop.txt"
models=(
  "M4r4-yolo11n-single-stage-retry4 single-stage-yolo $B/bundles/M4r4-yolo11n"
  "A1-mobilenet-motion-aug nano $B/bundles/A1-mobilenet-motion-aug"
  "M1-mobilenet-crop-s44 nano /home/jetson-nano/camera-glasses/nano-mobilenet-crop-s44"
  "M0-yoloe-mobileclip daepil $B/bundles/M0-daepil"
  "M0r-yoloe-mobileclip-reproduced clip-crop $B/bundles/M0r-clip-crop"
  "M6-yoloe-clip-b32 clip-crop $B/bundles/M6-clip-crop"
  "C2-detr-yoloe-motion-aug yoloe-crop $B/bundles/C2-detr-yoloe-motion-aug"
  "Y2-detr-yoloe-geometry yoloe-crop $B/bundles/Y2-detr-yoloe-geometry"
  "M2-detr-wide-roi-s42 nano /home/jetson-nano/camera-glasses/nano-detr-wide-roi-s42"
  "M3-dino-max-s42 nano /home/jetson-nano/camera-glasses/nano-dino-max-s42"
)
for spec in "${models[@]}"; do
  set -- $spec
  echo "$(date -Iseconds) start $1" >> "$OUT/run.log"
  (cd $B/code && runuser -u jetson-nano -- env LD_LIBRARY_PATH=/usr/local/cuda-10.2/targets/aarch64-linux/lib OPENBLAS_CORETYPE=ARMV8 \
    timeout 900 python3 -u -m hw.benchmark_pipeline_frames --model "$1" --runtime "$2" --bundle "$3" \
    --yoloe $B/yoloe-26n-seg.onnx --calibration $B/yoloe-eye-calibration-train.json \
    --frames $B/frames --frame-list $B/frame-list.json --out "$OUT/$1") > "$OUT/$1.log" 2>&1
  echo "$(date -Iseconds) end $1 exit $?" >> "$OUT/run.log"
  sleep 30  # let the board cool and free memory before the next model
done
echo "finished $(date -Iseconds)" >> "$OUT/run.log"
