#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run .tflite models with the coprocessor RTL (rtl/cop, size: cop_config.sh) behind a PC as the host, and compare with the PC build on TFLite Micro's
# own kernels.   run_cop.sh model.tflite ...      (needs <model>.in next to each model, see make_inputs.py; JOBS= simulators at a time)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); O=$ROOT/build/npu; S=$ROOT/npu_soc; PY=$ROOT/build/npu_venv/bin/python
. "$S/sim/cop_config.sh"; B=$O/cop_host/$COP_TAG; mkdir -p "$B"
. "$S/sim/cop_app.sh"
build() {
  cop_app_build "$B" && c++ -O2 -std=c++17 -DNPU_DMA_SECTION -w -I"$S/sw" -I"$S/sim" -I"$B/obj" -I"$V" -I"$V/vltstd" -c -o "$B/cop_host.o" "$S/sim/cop_host.cc"
}
build > "$B/build.log" 2>&1 || { grep -n "error" "$B/build.log" | head; exit 1; }
one() {
  local m n d ref image
  m=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); n=$(basename "$m" .tflite); d=$O/bench_cop/$COP_TAG/$n; image=${m%.tflite}.in ref=$m
  mkdir -p "$d"
  if grep -aq TFLite_Detection_PostProcess "$m"; then          # as in run_zoo.sh
    "$PY" "$S/model/fix_model.py" "$m" "$d/reference.tflite" > /dev/null && "$PY" "$S/model/fix_model.py" "$m" "$d/model.tflite" --int8 > /dev/null || return 1
    m=$d/model.tflite ref=$d/reference.tflite
  fi
  { make -s -C "$S/sw" host APP=bench IMAGE="$image" ARENA_KB=0 MODEL="$ref" H="$d/host" && "$d/host/bench" > "$d/ref.txt" &&
    "$PY" "$S/model/gen_ops.py" "$m" "$S/sw/npu_kernels.h" > "$d/model_ops.inc" &&
    c++ $FLAGS -DBENCH_FUSE -DMODEL_OPS="\"$d/model_ops.inc\"" -c -o "$d/bench.o" "$S/sw/bench.cc" &&
    cc -DMODEL="\"$m\"" -DIMAGE="\"$image\"" -c -o "$d/data.o" "$S/sw/data.S" &&
    c++ -o "$d/bench" "$d/bench.o" "$d/data.o" "$B"/*.o "$B/obj/libVnpu_cop.a" "$B/obj/libverilated.a" "$O/lib/host/libtflm.a"; } > "$d/build.log" 2>&1 \
    || { echo "$n: build failed, see $d/build.log"; return 1; }
  "$d/bench" > "$d/cop.txt" || { echo "$n: failed: $(tail -1 "$d/cop.txt")"; return 1; }
  grep -q '^done status 0' "$d/cop.txt" || { echo "$n: did not finish"; return 1; }
  if diff <(grep -E '^(crc|done)' "$d/ref.txt") <(grep -E '^(crc|done)' "$d/cop.txt") > "$d/diff.txt"; then echo "$n: bit-exact; $(grep '^cop' "$d/cop.txt")"
  else echo "$n: MISMATCH"; cat "$d/diff.txt"; return 1; fi
}
rc=0; pids=()
for m in "$@"; do
  one "$m" & pids+=($!)
  if [ ${#pids[@]} -ge "${JOBS:-4}" ]; then wait "${pids[0]}" || rc=1; pids=("${pids[@]:1}"); fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done; exit $rc
