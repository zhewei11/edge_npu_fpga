#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Several models in one process on one coprocessor (size: cop_config.sh), with injected hardware errors: shared_test.cc
#   [SEEDS="1 2 3 4"] [FRAMES=40] run_shared.sh model.tflite ...      (needs <model>.in next to each model, see make_inputs.py)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); O=$ROOT/build/npu; S=$ROOT/npu_soc; PY=$ROOT/build/npu_venv/bin/python
. "$S/sim/cop_config.sh"; . "$S/sim/cop_app.sh"; B=$O/cop_shared/$COP_TAG; mkdir -p "$B"
build() {
  local m
  cop_app_build "$B" || return 1
  for m in "$@"; do "$PY" "$S/model/gen_ops.py" "$m" "$S/sw/npu_kernels.h" || return 1; done | sort -u > "$B/model_ops.inc"
  c++ $FLAGS -frtti -I"$B/obj" -I"$V" -I"$V/vltstd" -DMODEL_OPS="\"$B/model_ops.inc\"" -c -o "$B/shared_test.o" "$S/sim/shared_test.cc" &&
    c++ -o "$B/shared_test" "$B"/*.o "$B/obj/libVnpu_cop.a" "$B/obj/libverilated.a" "$O/lib/host/libtflm.a"
}
build "$@" > "$B/build.log" 2>&1 || { grep -n "error\|ndefined\|symbol" "$B/build.log" | head -20; exit 1; }
rc=0; pids=()
for s in ${SEEDS:-1 2 3 4}; do "$B/shared_test" "$s" "${FRAMES:-40}" "$@" > "$B/seed$s.txt" 2>&1 & pids+=($!); done
for x in id version; do NO_NPU=$x "$B/shared_test" 1 $# "$@" > "$B/no_$x.txt" 2>&1 & pids+=($!); done        # each model once, without the NPU
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for s in ${SEEDS:-1 2 3 4}; do cat "$B/seed$s.txt"; done
cat "$B"/no_{id,version}.txt
[ $rc = 0 ] && echo "PASS: $COP_TAG, models that share the NPU" || echo "FAILED: $COP_TAG, models that share the NPU"; exit $rc
