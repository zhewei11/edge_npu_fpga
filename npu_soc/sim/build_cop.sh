#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build build/npu/cop/<size>/obj/Vnpu_cop (see tb_cop.cpp; size: cop_config.sh).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); S=$ROOT/npu_soc
. "$S/sim/cop_config.sh"; B=$ROOT/build/npu/cop/$COP_TAG
mkdir -p "$B"
rm -f "$B/obj/Vnpu_cop"                                    # the makefile does not know that the driver is linked in
cc -O2 -Wall -Wextra -DCOP_TEST -c -o "$B/npu_cop.o" "$S/sw/npu_cop.c"
verilator --cc --exe --build -j "${BUILD_JOBS:-8}" ${COP_VERILATOR:-} -O3 --x-assign unique --x-initial unique --assert -Wno-fatal -Wno-WIDTH -Mdir "$B/obj" --top npu_cop \
  -CFLAGS "-O2 -std=c++17 -I$S/sw -I$S/sim -DCOP_TEST $COP_DEF" -LDFLAGS "$B/npu_cop.o" "${COP_RTL[@]}" "$S/sim/tb_cop.cpp" > "$B/build.log" 2>&1 \
  || { grep -n "error\|undefined" "$B/build.log" | head -20; exit 1; }
