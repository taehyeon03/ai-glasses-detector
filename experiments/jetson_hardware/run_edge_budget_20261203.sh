#!/bin/bash
set -eu
cd /home/jetson-nano/camera-glasses/live
out=../logs/edge-budget-live-20261203
install -d -o jetson-nano -g jetson-nano "$out"
python3 -u - > "$out/power.csv" <<'PY' &
import csv,glob,time,sys
from pathlib import Path
device=Path(glob.glob('/sys/bus/i2c/devices/6-0040/iio:device*')[0])
names=[(device/('rail_name_%d'%i)).read_text().strip() for i in range(3)]
out=csv.writer(sys.stdout)
out.writerow(['monotonic_s']+names)
while True:
    values=[int((device/('in_power%d_input'%i)).read_text()) for i in range(3)]
    out.writerow([time.monotonic()]+values)
    time.sleep(.1)
PY
sensor_pid=$!
trap 'kill "$sensor_pid" 2>/dev/null || true' EXIT
sleep 8
for model in mobilenet-crop-s44 detr-wide-roi-s42 dino-max-s42; do
  backend=hybrid
  if [ "$model" = mobilenet-crop-s44 ]; then backend=trt; fi
  runuser -u jetson-nano -- env LD_LIBRARY_PATH=/usr/local/cuda-10.2/targets/aarch64-linux/lib OPENBLAS_CORETYPE=ARMV8 OPENBLAS_NUM_THREADS=1 timeout 180 python3 -u -m hw.benchmark_bundle --bundle "../nano-$model" --backend "$backend" --runs 8 --warmup 3 --reference ../nano-reference-20261203/reference.json --out "$out/$model"
done
