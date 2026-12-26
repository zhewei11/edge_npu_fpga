#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build build/npu/unit/obj/Vtb_npu_top (see tb_npu.cpp). COP=1: the same tests on the stand-alone
# coprocessor of the size given by cop_config.sh, build/npu/unit_cop/<size>/obj/Vnpu_cop.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); B=$ROOT/build/npu/unit; S=$ROOT/npu_soc
INC="-I$S/sw -I$ROOT/third_party/tflite-micro -I$ROOT/third_party/flatbuffers-25.9.23/include"
RTL=("$S/sim/public.vlt" "$S"/rtl/npu_{core,requant,tcm}.v "$S/sim/tb_npu_top.v") TOP=tb_npu_top SW=npu
[ -n "${COP:-}" ] && { . "$S/sim/cop_config.sh"; B=${B}_cop/$COP_TAG RTL=("${COP_RTL[@]}") TOP=npu_cop SW=npu_cop; INC="$INC -I$S/sim -DNPU_COP -DCOP_TEST $COP_DEF"; }
mkdir -p "$B"
rm -f "$B/obj/V$TOP"                                    # the makefile does not know that the driver is linked in
cc -O2 -Wall -Wextra ${COP:+-DCOP_TEST} -c -o "$B/npu.o" "$S/sw/$SW.c"
verilator --cc --exe --build -j "${BUILD_JOBS:-8}" ${COP_VERILATOR:-} -O3 --x-assign fast -Wno-fatal -Wno-WIDTH -Mdir "$B/obj" --top $TOP \
  -CFLAGS "-O2 -std=c++17 -DNDEBUG -DTF_LITE_STATIC_MEMORY $INC" -LDFLAGS "$B/npu.o" \
  "${RTL[@]}" "$S/sim/tb_npu.cpp" \
  "$ROOT/third_party/tflite-micro/tensorflow/lite/micro/kernels/internal/common.cc" > "$B/build.log" 2>&1 \
  || { grep -n "error\|undefined" "$B/build.log" | head -20; exit 1; }
