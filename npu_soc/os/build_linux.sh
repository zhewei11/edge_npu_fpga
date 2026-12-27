#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Linux for the Cortex-A53, in a container: kernel, NPU driver and device tree -> build/os/linux/{voluntary,rt}, the program -> build/os/app/linux/npu_app
#   build_linux.sh [voluntary] [rt] [app]        needs Docker and scripts/fetch_deps.sh os. The kernel is built in the volume edge-npu-linux.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); H=$ROOT/npu_soc/os; O=$ROOT/build/os; mkdir -p "$O/app"
"$ROOT/build/npu_venv/bin/python" -B "$H/app/ops.py" > "$O/app/ops.new"
cmp -s "$O/app/ops.new" "$O/app/model_ops.inc" || cp "$O/app/ops.new" "$O/app/model_ops.inc"
I=edge-npu-fpga/linux-build
docker image inspect $I > /dev/null 2>&1 || docker build -t $I "$H/linux"
run() { docker run --rm -e JOBS="${JOBS:-8}" -v edge-npu-linux:/work -v "$ROOT":/src:ro -v "$O":/out $I bash -c "$1"; }
for w in ${@:-voluntary rt app}; do
  case $w in
    app) run 'make -s -j $JOBS -f /src/npu_soc/os/app/Makefile TARGET=linux O=/out/app/linux OPS=/out/app/model_ops.inc /out/app/linux/npu_app' ;;
    *) run "/src/npu_soc/os/linux/build_kernel.sh $w" ;;
  esac
done
