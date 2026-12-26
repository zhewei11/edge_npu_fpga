#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# All bit-exact tests of the coprocessor in one size (environment: see cop_config.sh).
#   [N=16 CORES=4 ...] test_cop.sh [random operators per seed] [tests per TFLite kernel; 0: none] [random graphs per seed]
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); S=$ROOT/npu_soc/sim; n=${1:-1000}; k=${2:-200}; g=${3:-50}
. "$S/cop_config.sh"; export N CORES RQ KB WAW XB BANKS MAXB OST PAW COP=1
if [ $((N << WAW)) -lt 4096 ] || [ "$KB" -lt $((16 * N)) ]; then k=0; echo "$COP_TAG: too small for the TFLite kernels (4096 inputs per filter); hardware tests only"; fi
wait_all() { local rc=0 p; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }
"$S/build_cop.sh" & a=$!; "$S/build_unit.sh" & wait_all $a $! || exit 1
pids=(); O=$ROOT/build/npu
for s in 1 2 3 4; do
  "$O/cop/$COP_TAG/obj/Vnpu_cop" $s & pids+=($!)
  "$O/unit_cop/$COP_TAG/obj/Vnpu_cop" $s "$n" & pids+=($!)
done
rc=0; wait_all "${pids[@]}" || rc=1
# graphs of operators whose tensors stay on the chip (sw/npu_fuse.h), each also as the next frame
pids=(); for s in 1 2 3 4; do "$O/unit_cop/$COP_TAG/obj/Vnpu_cop" $s "$g" graphs & pids+=($!); done; wait_all "${pids[@]}" || rc=1
[ "$k" = 0 ] || "$S/run_kernels.sh" 1 "$k" || rc=1
[ $rc = 0 ] && echo "PASS: $COP_TAG" || echo "FAILED: $COP_TAG"; exit $rc
