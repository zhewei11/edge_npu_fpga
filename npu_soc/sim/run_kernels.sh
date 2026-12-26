#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Random tests of every NPU kernel against its TFLite Micro reference, one process per operator.   run_kernels.sh [seed] [tests]
# COP=1: on the stand-alone coprocessor of the size given by cop_config.sh (odd seeds: with random memory timing)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); B=$ROOT/build/npu/kernels SIM=Vtb_kernels_top; seed=${1:-1}; n=${2:-300}
[ -n "${COP:-}" ] && { . "$ROOT/npu_soc/sim/cop_config.sh"; B=${B}_cop/$COP_TAG SIM=Vnpu_cop; }
SIM=$B/obj/$SIM
"$ROOT/npu_soc/sim/build_kernels.sh" || exit 1
rm -f "$B"/[A-Z]*.log; export B seed n SIM
printf '%s\n' ${OPS:-CONV_2D DEPTHWISE_CONV_2D FULLY_CONNECTED TRANSPOSE_CONV BATCH_MATMUL LSTM MAX_POOL_2D AVERAGE_POOL_2D MEAN SOFTMAX \
  ADD SUB MUL SQUARED_DIFFERENCE PRELU MAX_MIN TABLE CONVERT FLOOR_DIV DETECT RESIZE_NEAREST RESIZE_BILINEAR \
  TRANSPOSE CONCATENATION PAD SPLIT PACK SLICE DEPTH_SPACE BATCH_SPACE} |
  xargs -P "${JOBS:-6}" -n 1 sh -c '"$SIM" "$seed" "$n" "$0" > "$B/$0.log" 2>&1; echo "exit $?" >> "$B/$0.log"'
bad=0
for f in "$B"/[A-Z]*.log; do
  if tail -1 "$f" | grep -q "exit 0"; then sed -n '/^operator/,/^PASS/p' "$f" | grep -v "^operator\|^PASS"; else bad=1; echo "FAILED: $f"; grep -v "^operator" "$f" | tail -12 | cut -c1-240; fi
done
echo "columns: operator, tests, done by the new kernel (rest: reference), failed, refused by the reference, jobs, NPU cycles"
[ $bad = 0 ] && echo "ALL KERNELS PASS (seed $seed)"; exit $bad
