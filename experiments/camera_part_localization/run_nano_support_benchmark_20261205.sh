#!/bin/bash
# Jetson Nano measurement of the light camera-part detector (L1), alone and as a support of five base models (2026-12-05).
# Question: how much latency and memory does L1 add to each base model on the target board?
# Conditions are those of nano-pipeline-benchmark-20261204-retry1:
#   the camera service is stopped, the clocks stay with DVFS, and every ONNX Runtime session uses 4 threads;
#   the input is the same 100 permitted N1 frames (frame-list.json with sha256), run in one process per model;
#   a root sampler writes power.csv.
# Each base model runs again here without L1, so that the base and base+L1 numbers come from the same session.
# The pipeline with L1 runs the base model and then L1 on every frame, one after the other (hw/camera_part_support.py).
# M1 and A1 already run YuNet, but L1 runs its own YuNet here, so this time is an upper bound for those two.
# Code: hw/ and pipeline/ of branch experiments/camera-part-localization, copied to $B/code-part-20261205.
# L1 bundle: model.onnx (sha256 e35283ce...) and config.json of runs/camera-part-yolo11n-20261205,
#            plus face_detection_yunet_2023mar_224.onnx copied from the A1 bundle.
# The smoke test before this run used 6 frames with the service running: the Nano L1 scores matched the PC scores within 6e-8.
# Run as root once: sudo bash run_nano_support_benchmark_20261205.sh
# The camera service is started again at the end, also when a model fails.
set -u
B=/home/jetson-nano/camera-glasses/bench-20261204
RUN=nano-part-support-benchmark-20261205
CODE=$B/code-part-20261205
L1=$B/bundles/L1-camera-part-yolo11n
OUT=$B/results/$RUN
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
install -d -o jetson-nano -g jetson-nano "$OUT"
trap 'restart' EXIT
{
  echo "started $(date -Iseconds)"
  echo "command: sudo bash $0"
  echo "code sha256:"; (cd $CODE && find hw pipeline -name '*.py' | sort | xargs sha256sum)
  echo "L1 bundle sha256:"; sha256sum $L1/*
} > "$OUT/run.log"
python3 -u - > "$OUT/power.csv" <<'PY' &
import csv, glob, sys, time
from pathlib import Path
device = Path(glob.glob('/sys/bus/i2c/devices/6-0040/iio:device*')[0])
names = [(device / ('rail_name_%d' % i)).read_text().strip() for i in range(3)]
out = csv.writer(sys.stdout)
out.writerow(['monotonic_s'] + names)
while True:
    out.writerow([time.monotonic()] + [int((device / ('in_power%d_input' % i)).read_text()) for i in range(3)])
    sys.stdout.flush()
    time.sleep(.1)
PY
sensor_pid=$!
restart() { kill "$sensor_pid" 2>/dev/null || true; systemctl start camera-glasses.service; echo "service: $(systemctl is-active camera-glasses.service)" >> "$OUT/run.log"; }
systemctl stop camera-glasses.service
echo "service stopped: $(systemctl is-active camera-glasses.service)" >> "$OUT/run.log"
nvpmodel -q > "$OUT/nvpmodel.txt" 2>&1
echo "jetson_clocks not applied (DVFS)" >> "$OUT/run.log"
jetson_clocks --show > "$OUT/clocks-during-run.txt" 2>&1
sleep 30
free -m > "$OUT/memory-after-service-stop.txt"
# name runtime bundle [part bundle]
models=(
  "L1-camera-part-yolo11n camera-part $L1"
  "M4r4-yolo11n-single-stage-retry4 single-stage-yolo $B/bundles/M4r4-yolo11n"
  "M4r4-yolo11n-single-stage-retry4+L1 single-stage-yolo $B/bundles/M4r4-yolo11n $L1"
  "M1-mobilenet-crop-s44 nano /home/jetson-nano/camera-glasses/nano-mobilenet-crop-s44"
  "M1-mobilenet-crop-s44+L1 nano /home/jetson-nano/camera-glasses/nano-mobilenet-crop-s44 $L1"
  "A1-mobilenet-motion-aug nano $B/bundles/A1-mobilenet-motion-aug"
  "A1-mobilenet-motion-aug+L1 nano $B/bundles/A1-mobilenet-motion-aug $L1"
  "M0r-yoloe-mobileclip-reproduced clip-crop $B/bundles/M0r-clip-crop"
  "M0r-yoloe-mobileclip-reproduced+L1 clip-crop $B/bundles/M0r-clip-crop $L1"
  "M6-yoloe-clip-b32 clip-crop $B/bundles/M6-clip-crop"
  "M6-yoloe-clip-b32+L1 clip-crop $B/bundles/M6-clip-crop $L1"
)
for spec in "${models[@]}"; do
  set -- $spec
  part=()
  [ $# -ge 4 ] && part=(--part-bundle "$4")
  echo "$(date -Iseconds) start $1" >> "$OUT/run.log"
  (cd $CODE && runuser -u jetson-nano -- env LD_LIBRARY_PATH=/usr/local/cuda-10.2/targets/aarch64-linux/lib OPENBLAS_CORETYPE=ARMV8 \
    timeout 900 python3 -u -m hw.benchmark_pipeline_frames --threads 4 --model "$1" --runtime "$2" --bundle "$3" "${part[@]}" \
    --yoloe $B/yoloe-26n-seg.onnx --calibration $B/yoloe-eye-calibration-train.json \
    --frames $B/frames --frame-list $B/frame-list.json --out "$OUT/$1") > "$OUT/$1.log" 2>&1
  echo "$(date -Iseconds) end $1 exit $?" >> "$OUT/run.log"
  sleep 30  # let the board cool and free memory before the next model
done
echo "finished $(date -Iseconds)" >> "$OUT/run.log"
