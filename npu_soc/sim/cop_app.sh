# SPDX-License-Identifier: Apache-2.0
# Sourced by run_cop.sh and run_shared.sh, after cop_config.sh: programs that run TFLite Micro and the NPU kernels as the host CPU would, with the RTL behind them.
make -s -C "$S/sw" "$O/lib/host/libtflm.a" || exit 1
FLAGS="-O2 -std=c++17 -DNDEBUG -DUSE_NPU=1 -DARENA_KB=0 -DNPU_DMA_SECTION -fno-exceptions -fno-rtti -fno-threadsafe-statics -w -I$S/sw -I$S/sim $(make -s -C "$S/sw" print-tflm-flags)"
M=$ROOT/third_party/tflite-micro/tensorflow/lite/micro
V=$(verilator --getenv VERILATOR_ROOT)/include
cop_app_build() {                                        # <directory>: obj/ = the RTL, *.o = driver and kernels
  local B=$1 pids=() p f
  mkdir -p "$B"
  verilator --cc -O3 --x-assign fast -Wno-fatal -Wno-WIDTH -Mdir "$B/obj" --top npu_cop "${COP_RTL[@]}" || return 1
  make -s -j "${BUILD_JOBS:-4}" -C "$B/obj" -f Vnpu_cop.mk OPT_FAST="-O3" libVnpu_cop.a libverilated.a || return 1
  cc -O2 -Wall -DNPU_DMA_SECTION -c -o "$B/npu_cop.o" "$S/sw/npu_cop.c" || return 1
  for f in "$S"/sw/npu_kernels{,_tensor,_copy,_misc,_detect}.cc "$S/sw/npu_arena.cc" "$M"/{debug_log,micro_time,system_setup}.cc; do
    c++ $FLAGS -c -o "$B/$(basename "$f" .cc).o" "$f" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || return 1; done
}
