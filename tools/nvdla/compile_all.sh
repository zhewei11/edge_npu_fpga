#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compile every network instance listed in a model manifest with the open-source
# NVDLA compiler (nvdla/sw prebuilt x86-ubuntu binary) for nv_small / INT8.
#
#   tools/nvdla/compile_all.sh build/models/mtcnn build/loadables
#
# Runs natively on x86-64 Linux, otherwise inside the edge-npu-fpga/nvdla-tools
# container (docker/Dockerfile.nvdla, linux/amd64).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODELS="$(cd "${1:-$ROOT/build/models/mtcnn}" && pwd)"
OUT="${2:-$ROOT/build/loadables}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
CONFIG="${NVDLA_CONFIG:-nv_small}"
IMAGE="${NVDLA_TOOLS_IMAGE:-edge-npu-fpga/nvdla-tools}"

NETS=$(python3 -c "import json,sys; print(' '.join(n['name'] for n in json.load(open(sys.argv[1]))['networks']))" "$MODELS/manifest.json")

script=$(cat <<'EOS'
set -e
C=$ROOT/third_party/nvdla-sw/prebuilt/x86-ubuntu
export LD_LIBRARY_PATH=$C
for n in $NETS; do
  d=$MODELS/$n
  rm -rf "$OUT/$n"; mkdir -p "$OUT/$n"; cd "$OUT/$n"
  # the prebuilt compiler mishandles long paths for --calibtable: use local copies
  cp "$d/$n.prototxt" "$d/$n.caffemodel" "$d/$n.calib.json" .
  if ! "$C/nvdla_compiler" --prototxt "$n.prototxt" --caffemodel "$n.caffemodel" -o . \
        --profile fast-math --cprecision int8 --configtarget "$CONFIG" \
        --calibtable "$n.calib.json" --quantizationMode per-kernel --batch 1 \
        --informat nchw > compile.log 2>&1; then
     echo "FAILED: $n"; tail -20 compile.log; exit 1
  fi
  grep -qi "error" compile.log && { echo "ERRORS in $n:"; grep -i error compile.log; exit 1; }
  mv fast-math.nvdla "$n.nvdla"; rm -rf .wisdom.dir output.protobuf "$n.caffemodel"
  echo "ok  $n  ($(stat -c %s $n.nvdla) bytes)"
done
EOS
)

if [[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]]; then
  ROOT="$ROOT" MODELS="$MODELS" OUT="$OUT" NETS="$NETS" CONFIG="$CONFIG" bash -c "$script"
else
  docker run --rm --platform linux/amd64 -v "$ROOT":"$ROOT" -v "$MODELS":"$MODELS" -v "$OUT":"$OUT" \
    -e ROOT="$ROOT" -e MODELS="$MODELS" -e OUT="$OUT" -e NETS="$NETS" -e CONFIG="$CONFIG" \
    "$IMAGE" bash -c "$script"
fi
