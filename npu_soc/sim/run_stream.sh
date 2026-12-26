#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Hop-by-hop inference of a causal time-series model on the coprocessor (size: cop_config.sh), compared byte for byte with the whole recording on TFLite
# Micro's own kernels.   [RATE=input rows per second] [MHZ=100] run_stream.sh model.tflite frames ...      (needs <model>.in, see make_inputs.py)
# KEEP=1: nothing is built again; ENGINE_DONE=1: only the model is converted (several models at the same time)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); O=$ROOT/build/npu; S=$ROOT/npu_soc; PY=$ROOT/build/npu_venv/bin/python
. "$S/sim/cop_config.sh"; B=$O/stream/$COP_TAG; mkdir -p "$B"
m=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); n=$(basename "$m" .tflite); d=$O/stream/$n; mkdir -p "$d"; shift
V=$(verilator --getenv VERILATOR_ROOT)/include; image=${m%.tflite}.in
convert() {                                              # the same for every size of the NPU
  make -s -C "$S/sw" "$O/lib/host/libtflm.a" && make -s -C "$S/sw" host APP=bench IMAGE="$image" ARENA_KB=0 MODEL="$m" H="$d/host" && BENCH_OUT="$d/reference.bin" "$d/host/bench" > "$d/reference.txt" || return 1
  local F M=$ROOT/third_party/tflite-micro/tensorflow/lite/micro f pids=() p
  F="-O1 -std=c++17 -DNDEBUG -DUSE_NPU=1 -fno-exceptions -fno-rtti -fno-threadsafe-statics -w -I$S/sw $(make -s -C "$S/sw" print-tflm-flags)"
  "$PY" "$S/model/gen_ops.py" "$m" "$S/sw/npu_kernels.h" > "$d/model_ops.inc" || return 1
  for f in "$S"/sw/npu_kernels{,_tensor,_copy,_misc,_detect}.cc "$M"/{debug_log,micro_time,system_setup}.cc; do c++ $F -c -o "$d/$(basename "$f" .cc).o" "$f" & pids+=($!); done
  c++ $F -DMODEL_OPS="\"$d/model_ops.inc\"" -c -o "$d/stream_convert.o" "$S/model/stream_convert.cc" & pids+=($!)
  cc -DMODEL="\"$m\"" -DIMAGE="\"$image\"" -c -o "$d/data.o" "$S/sw/data.S" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p" || return 1; done
  c++ -o "$d/convert" "$d"/*.o "$O/lib/host/libtflm.a"
}
engine() {
  verilator --cc -O3 --x-assign fast -Wno-fatal -Wno-WIDTH -Mdir "$B/obj" --top npu_cop "${COP_RTL[@]}" && make -s -j "${BUILD_JOBS:-4}" -C "$B/obj" -f Vnpu_cop.mk OPT_FAST="-O3" libVnpu_cop.a libverilated.a || return 1
  cc -O2 -Wall -Wextra -DNPU_DMA_SECTION -c -o "$B/npu_cop.o" "$S/sw/npu_cop.c" && cc -O2 -Wall -Wextra -c -o "$B/stream.o" "$S/sw/stream.c" || return 1
  c++ -O2 -std=c++17 -DNPU_DMA_SECTION -w -I"$S/sw" -I"$S/sim" -I"$B/obj" -I"$V" -I"$V/vltstd" -o "$B/stream_test" "$S/sim/stream_test.cc" "$B/npu_cop.o" "$B/stream.o" "$B/obj/libVnpu_cop.a" "$B/obj/libverilated.a"
}
if [ -z "${KEEP:-}" ]; then
  convert > "$d/build.log" 2>&1 & c=$!
  [ -n "${ENGINE_DONE:-}" ] || engine > "$B/build.log" 2>&1 || { grep -n "error" "$B/build.log" | head; exit 1; }
  wait $c || { echo "$n: build failed, see $d/build.log"; exit 1; }
  "$d/convert" "$d/net.stream" > "$d/convert.txt" || exit 1
fi
echo "$n on $COP_TAG: $(cat "$d/convert.txt")"
rc=0; pids=()
for f in "$@"; do "$B/stream_test" "$d/net.stream" "$image" "$d/reference.bin" "$f" "${MHZ:-100}" "${RATE:-0}" > "$d/$COP_TAG.$f${TAG:-}.txt" & pids+=($!); done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
for f in "$@"; do cat "$d/$COP_TAG.$f${TAG:-}.txt"; done; exit $rc
