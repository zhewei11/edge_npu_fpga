#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The coprocessor's RTL as a library for the QEMU device: build/os/rtl/<size>.so      size: N= CORES= .. as in sim/cop_config.sh
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); S=$ROOT/npu_soc; . "$S/sim/cop_config.sh"
B=$ROOT/build/os/rtl/$COP_TAG; mkdir -p "$B"; V=$(verilator --getenv VERILATOR_ROOT)/include
{ verilator --cc -O3 --x-assign fast -Wno-fatal -Wno-WIDTH -CFLAGS -fPIC -Mdir "$B/obj" --top npu_cop "${COP_RTL[@]}" &&
  make -s -j "${BUILD_JOBS:-4}" -C "$B/obj" -f Vnpu_cop.mk OPT_FAST="-O3" libVnpu_cop.a libverilated.a &&
  c++ -shared -fPIC -O2 -std=c++17 -w -I"$S/sw" -I"$S/sim" -I"$S/os/qemu" -I"$B/obj" -I"$V" -I"$V/vltstd" -o "$B.so" "$S/os/qemu/npu_rtl.cc" "$B/obj/libVnpu_cop.a" "$B/obj/libverilated.a"
} > "$B/build.log" 2>&1 || { grep -n "error" "$B/build.log" | head; exit 1; }
echo "$B.so"
