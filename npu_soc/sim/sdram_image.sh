#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# sdram_image.sh <file> <dir>: put the memory files that preload <file> into the simulated SDRAM in <dir>
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); F=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
D=$ROOT/build/npu/sdram/$(shasum -a 256 "$F" | cut -c1-16)
if [ ! -f "$D/ok" ]; then
  mkdir -p "$D"
  "$ROOT/third_party/litex/.venv/bin/python" "$ROOT/npu_soc/soc/npu_soc.py" --sdram --sdram-init "$F" --output-dir "$D" > "$D/log.txt" 2>&1 || { tail -5 "$D/log.txt"; exit 1; }
  touch "$D/ok"
fi
ln -sf "$D"/gateware/npu_soc_mem_grain*.init "$2/"
