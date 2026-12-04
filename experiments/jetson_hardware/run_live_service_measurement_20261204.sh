#!/bin/bash
# Stage 2 of the Nano measurement (2026-12-04): each candidate runs inside the camera service.
# Stage 1 (run_pipeline_benchmark_20261204*.sh) stopped the service and fed 100 stored frames.
# Here the CSI camera, the MJPEG preview and the web page stay on, as in real use.
# Each model is selected through the web API and measured with hw/measure_live_service.py:
#   capture-to-decision latency, decisions per second, board RAM, service RSS, temperatures, CPU and GPU load,
#   in 5-minute windows to show drift.
# M6 and M4 run 30 minutes (stability); M0r and M1 run 5 minutes (latency only).
# A person with ordinary glasses must sit in front of the camera: without a face or glasses the pipeline stops
# at the detector, and the latency is not that of a full prediction (the summary counts these frames by reason).
# The live false-positive rate needs a labelled session and stays pending.
# Run on the Nano as jetson-nano, after the service was restarted with the M4, M6 and M0r bundles validated:
#   bash run_live_service_measurement_20261204.sh "one person, ordinary glasses, indoor light"
set -u
SCENE=${1:?describe what the camera sees}
RUN=live-service-measurement-20261204
OUT=/home/jetson-nano/camera-glasses/live-measure/$RUN
if [ -e "$OUT" ]; then echo "$OUT exists; choose a new run id" >&2; exit 1; fi
mkdir -p "$OUT"
cd /home/jetson-nano/camera-glasses/live
{
  echo "started $(date -Iseconds)"
  echo "command: bash $0 \"$SCENE\""
  echo "service: $(systemctl is-active camera-glasses.service)"
  echo "code sha256:"; find hw pipeline -name '*.py' | sort | xargs sha256sum
  nvpmodel -q 2>&1 | grep -i mode
  cat /etc/nv_tegra_release
} > "$OUT/run.log"
for spec in "m6-clip-b32 30" "m4-yolo11n 30" "m0r-mobileclip 5" "mobilenet-crop-s44 5"; do
  set -- $spec
  echo "$(date -Iseconds) start $1 $2 min" >> "$OUT/run.log"
  OPENBLAS_CORETYPE=ARMV8 timeout $(( $2 * 60 + 600 )) python3 -u -m hw.measure_live_service --model "$1" --minutes "$2" \
    --scene "$SCENE" --out "$OUT/$1" > "$OUT/$1.log" 2>&1
  echo "$(date -Iseconds) end $1 exit $?" >> "$OUT/run.log"
done
echo "finished $(date -Iseconds)" >> "$OUT/run.log"
