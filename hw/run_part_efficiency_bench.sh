#!/usr/bin/env bash
set -u
script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/camera-glasses/trt-efficiency-pilot" || exit 1
export LD_LIBRARY_PATH="$PWD/cli/usr/local/cuda-10.2/targets/aarch64-linux/lib:/usr/local/cuda-10.2/targets/aarch64-linux/lib"
export OPENBLAS_CORETYPE=ARMV8 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/../bench-20261204/code-part-20261205:$PWD/../live"
if ! sudo -n systemctl stop camera-glasses; then
  exit 1
fi
telemetry=""
restore() {
  if [ -n "$telemetry" ]; then kill "$telemetry" 2>/dev/null || true; fi
  sudo -n systemctl start camera-glasses
}
trap restore EXIT
if command -v tegrastats >/dev/null; then
  tegrastats --interval 500 > benchmark-tegrastats.log 2>&1 &
  telemetry=$!
fi
sudo -n nvpmodel -q > power-mode.txt 2>&1
bench=../bench-20261204/bundles
run_bench() {
  name="$1"
  script="$2"
  shift 2
  timeout -k 5 140 python3 -u "$script_dir/$script" "$@" --frames device-frames --out "$name.json" > "$name.log" 2>&1
  echo "$name status: $?"
}
run_bench conditional benchmark_conditional_parts.py --base "$bench/A1-mobilenet-motion-aug" --part "$bench/L1-camera-part-yolo11n"
run_bench mobile-timing benchmark_distilled_mobilenet.py --bundles mobile
cli=$PWD/cli/usr/src/tensorrt/bin/trtexec
build() {
  model="$1"
  source="$2"
  timeout -k 10 300 "$cli" --onnx="$source" --workspace=128 --fp16 --avgTiming=1 \
    --tacticSources=-CUDNN,-CUBLAS_LT --buildOnly --saveEngine="$model-fp16.engine" \
    > "$model-restricted-build.log" 2>&1
  echo "$model restricted build status: $?"
}
if [ ! -s joint-fp16.engine ]; then
  build joint-416 joint-416.onnx
  if [ -s joint-416-fp16.engine ]; then
    run_bench joint-416-time benchmark_glasses_yolo_backends.py --onnx joint-416.onnx --engine joint-416-fp16.engine --size 416 --part-gate
  fi
fi
if [ ! -s m4-fp16.engine ]; then
  build m4 ../nano-m4-yolo11n/model.onnx
fi
if [ -s m4-fp16.engine ]; then
  run_bench m4-time benchmark_glasses_yolo_backends.py --onnx ../nano-m4-yolo11n/model.onnx --engine m4-fp16.engine
fi
if [ -s joint-fp16.engine ]; then
  run_bench joint-time benchmark_glasses_yolo_backends.py --onnx joint.onnx --engine joint-fp16.engine --part-gate
fi
