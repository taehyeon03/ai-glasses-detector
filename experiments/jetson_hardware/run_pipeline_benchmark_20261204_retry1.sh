#!/bin/bash
# Second full run of every candidate pipeline on the Jetson Nano with the camera service stopped (2026-12-04).
# Why: in nano-pipeline-benchmark-20261204, A1 and C2 failed because their bundles had no
# face_detection_yunet_2023mar_224.onnx (the same file was copied in), and no model got power readings
# because the INA3221 rails are readable by root only. Here a root sampler writes power.csv for the whole run.
# Run as root once: sudo bash run_pipeline_benchmark_20261204_retry1.sh
# Each model runs in its own process as jetson-nano, on the same 100 permitted N1 frames, with ONNX Runtime on the CPU.
# Every ONNX Runtime session uses 4 intra-op threads here; the first run left 대필 and YOLOE sessions at 2.
# Clocks: by default the clocks stay with DVFS (schedutil, nvhost_podgov), as in the first run and in the service.
# So this run changes only the fixes above, and its numbers replace the first run in the common table.
# With CLOCKS=1, jetson_clocks pins the CPU, GPU and EMC at their MAXN maximum, and the run id ends in -clocks.
# That separate run shows how much DVFS changes each model's latency; the clocks are stored in
# clocks-before.conf and restored at the end.
#   sudo bash run_pipeline_benchmark_20261204_retry1.sh            (main run)
#   sudo CLOCKS=1 bash run_pipeline_benchmark_20261204_retry1.sh   (clock comparison)
# The camera service is started again at the end, also when a model fails.
set -u
B=/home/jetson-nano/camera-glasses/bench-20261204
CLOCKS=${CLOCKS:-0}
RUN=nano-pipeline-benchmark-20261204-retry1
[ "$CLOCKS" = 1 ] && RUN=$RUN-clocks
CODE=$B/code-retry1
OUT=$B/results/$RUN
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
install -d -o jetson-nano -g jetson-nano "$OUT"
trap 'restart' EXIT
{
  echo "started $(date -Iseconds)"
  echo "command: sudo bash $0"
  echo "code sha256:"; (cd $CODE && find hw pipeline -name '*.py' | sort | xargs sha256sum)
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
restart() { kill "$sensor_pid" 2>/dev/null || true; [ "$CLOCKS" = 1 ] && jetson_clocks --restore "$OUT/clocks-before.conf" && echo "clocks restored" >> "$OUT/run.log"; systemctl start camera-glasses.service; echo "service: $(systemctl is-active camera-glasses.service)" >> "$OUT/run.log"; }
systemctl stop camera-glasses.service
echo "service stopped: $(systemctl is-active camera-glasses.service)" >> "$OUT/run.log"
nvpmodel -q > "$OUT/nvpmodel.txt" 2>&1
if [ "$CLOCKS" = 1 ]; then
  jetson_clocks --store "$OUT/clocks-before.conf"
  jetson_clocks
  echo "jetson_clocks applied" >> "$OUT/run.log"
else
  echo "jetson_clocks not applied (DVFS)" >> "$OUT/run.log"
fi
jetson_clocks --show > "$OUT/clocks-during-run.txt" 2>&1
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
  (cd $CODE && runuser -u jetson-nano -- env LD_LIBRARY_PATH=/usr/local/cuda-10.2/targets/aarch64-linux/lib OPENBLAS_CORETYPE=ARMV8 \
    timeout 900 python3 -u -m hw.benchmark_pipeline_frames --threads 4 --model "$1" --runtime "$2" --bundle "$3" \
    --yoloe $B/yoloe-26n-seg.onnx --calibration $B/yoloe-eye-calibration-train.json \
    --frames $B/frames --frame-list $B/frame-list.json --out "$OUT/$1") > "$OUT/$1.log" 2>&1
  echo "$(date -Iseconds) end $1 exit $?" >> "$OUT/run.log"
  sleep 30  # let the board cool and free memory before the next model
done
echo "finished $(date -Iseconds)" >> "$OUT/run.log"
