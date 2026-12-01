#!/usr/bin/env bash
# Check the Jetson Nano software stack and build TensorRT engines for one model bundle.
#
#   bash hw/jetson_check.sh ~/models/BUNDLE            # report + trtexec FP16 build/benchmark
#   bash hw/jetson_check.sh ~/models/BUNDLE --maxn     # also switch to MAXN and lock clocks (sudo)
#
# Output: runs/jetson-check-<time>/ (text logs only, no images)
set -u
BUNDLE="${1:?usage: bash hw/jetson_check.sh BUNDLE [--maxn]}"
OUT="runs/jetson-check-$(date +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"
exec > >(tee "$OUT/report.txt") 2>&1

section() { printf '\n=== %s ===\n' "$1"; }

section "board"
cat /proc/device-tree/model 2>/dev/null; echo
cat /etc/nv_tegra_release 2>/dev/null || echo "not a Jetson (no /etc/nv_tegra_release)"
dpkg-query -W -f='${Package} ${Version}\n' nvidia-l4t-core nvidia-jetpack tensorrt 2>/dev/null
free -m
df -h / | tail -1

section "power mode"
if [ "${2:-}" = "--maxn" ]; then
  sudo nvpmodel -m 0 && sudo jetson_clocks && echo "MAXN + jetson_clocks applied"
fi
nvpmodel -q 2>/dev/null || echo "nvpmodel not found"

section "python packages"
python3 - <<'EOF'
import sys
print("python", sys.version.split()[0])
def show(name, extra=None):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "?"), extra(module) if extra else "")
    except Exception as error:
        print(name, "MISSING", type(error).__name__, error)
def gst(cv2):
    line = [l for l in cv2.getBuildInformation().splitlines() if "GStreamer" in l]
    return "| " + (line[0].strip() if line else "GStreamer: unknown") + " | FaceDetectorYN=" + str(hasattr(cv2, "FaceDetectorYN"))
show("numpy"); show("PIL"); show("cv2", gst); show("tensorrt")
show("onnxruntime", lambda ort: "| providers=" + ",".join(ort.get_available_providers()))
EOF

section "audio"
aplay -l 2>/dev/null || echo "aplay missing: sudo apt-get install -y alsa-utils"

section "camera"
ls /dev/video* 2>/dev/null || echo "no /dev/video*"
systemctl is-active nvargus-daemon 2>/dev/null

section "bundle"
ls -la "$BUNDLE"
python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print({k: m[k] for k in m if k in ('image_size','local_size','model_sha256','mode')})" "$BUNDLE/manifest.json"
python3 - "$BUNDLE/model.onnx" <<'EOF'
import hashlib, json, sys
from pathlib import Path
path = Path(sys.argv[1])
digest = hashlib.sha256(path.read_bytes()).hexdigest()
expected = json.loads((path.parent / "manifest.json").read_text()).get("model_sha256")
print("model.onnx sha256", digest, "OK" if digest == expected else "MISMATCH with manifest")
EOF

TRTEXEC=/usr/src/tensorrt/bin/trtexec
if [ -x "$TRTEXEC" ]; then
  for model in model.onnx face_detection_yunet_2023mar_224.onnx; do
    [ -f "$BUNDLE/$model" ] || { echo "skip $model (missing)"; continue; }
    name="${model%.onnx}"
    section "trtexec FP16: $model"
    "$TRTEXEC" --onnx="$BUNDLE/$model" --fp16 --workspace=1024 \
      --saveEngine="$OUT/$name.fp16.engine" --avgRuns=50 --duration=10 \
      > "$OUT/trtexec-$name.log" 2>&1
    status=$?
    grep -E "PASSED|FAILED|Error|Unsupported|mean =|percentile|GPU Compute Time" "$OUT/trtexec-$name.log" | tail -12
    echo "exit=$status (full log: $OUT/trtexec-$name.log)"
  done
else
  echo "trtexec not found at $TRTEXEC"
fi

section "done"
echo "report: $OUT/report.txt"
