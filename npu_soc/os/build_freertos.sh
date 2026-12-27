#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# FreeRTOS firmware for the Cortex-A53 and the Cortex-R5F: build/os/app/{a53,r5}/npu_app (ELF).      build_freertos.sh [a53] [r5]
#   XDEFS=-DOS_ASSERT: a test build in which the kernel checks how it is used
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); O=$ROOT/build/os/app; mkdir -p "$O"
"$ROOT/build/npu_venv/bin/python" -B "$ROOT/npu_soc/os/app/ops.py" > "$O/ops.new"
cmp -s "$O/ops.new" "$O/model_ops.inc" || cp "$O/ops.new" "$O/model_ops.inc"
for t in ${@:-a53 r5}; do make -s -j "${JOBS:-8}" -f "$ROOT/npu_soc/os/app/Makefile" TARGET="$t" O="$O/$t" OPS="$O/model_ops.inc" ${XDEFS:+XDEFS="$XDEFS"} "$O/$t/npu_app"; done
