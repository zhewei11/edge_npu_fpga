#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build build/npu/kernels/obj/Vtb_kernels_top (see tb_kernels.cpp). COP=1: with the stand-alone coprocessor
# of the size given by cop_config.sh, build/npu/kernels_cop/<size>/obj/Vnpu_cop.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); B=$ROOT/build/npu/kernels; S=$ROOT/npu_soc; T=$ROOT/third_party/tflite-micro; M=$T/tensorflow/lite/micro
make -s -C "$S/sw" "$ROOT/build/npu/lib/host/libtflm.a"
FLAGS="-O2 -std=c++17 -DNDEBUG -I$S/sw $(make -s -C "$S/sw" print-tflm-flags)"
RTL=("$S/sim/public.vlt" "$S"/rtl/npu_{core,requant,tcm}.v "$S/sim/tb_kernels_top.v") TOP=tb_kernels_top SW=npu
[ -n "${COP:-}" ] && { . "$S/sim/cop_config.sh"; B=${B}_cop/$COP_TAG RTL=("${COP_RTL[@]}") TOP=npu_cop SW=npu_cop; FLAGS="$FLAGS -I$S/sim -DNPU_COP -DCOP_TEST -DNPU_DMA_SECTION"; }
mkdir -p "$B"
rm -f "$B/obj/V$TOP"                                    # the makefile does not know that the driver is linked in
cc -O2 -Wall -Wextra ${COP:+-DCOP_TEST -DNPU_DMA_SECTION} -c -o "$B/npu.o" "$S/sw/$SW.c"
for f in fake_micro_context mock_micro_graph debug_log micro_time system_setup; do
  c++ $FLAGS -fno-rtti -w -c -o "$B/$f.o" "$M/$f.cc" &
done
c++ $FLAGS -fno-rtti -w -c -o "$B/tb_context.o" "$S/sim/tb_context.cc" &
wait
printf 'extern int npu_fallbacks;\n#define NPU_FALLBACK() ((void)npu_fallbacks++)\n' > "$B/fallback.h"
verilator --cc --exe --build -j "${BUILD_JOBS:-8}" -O3 --x-assign fast -Wno-fatal -Wno-WIDTH -Mdir "$B/obj" --top $TOP \
  -CFLAGS "$FLAGS -include $B/fallback.h" -LDFLAGS "$B/npu.o $B/tb_context.o $B/fake_micro_context.o $B/mock_micro_graph.o $B/debug_log.o $B/micro_time.o $B/system_setup.o $ROOT/build/npu/lib/host/libtflm.a" \
  "${RTL[@]}" "$S/sim/tb_kernels.cpp" \
  "$S"/sw/npu_kernels{,_tensor,_copy,_misc,_detect}.cc > "$B/build.log" 2>&1 \
  || { grep -n "error\|undefined\|symbol" "$B/build.log" | head -20; exit 1; }
