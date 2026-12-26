#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run .tflite models through the whole SoC and compare with the PC build.
#   run_zoo.sh model.tflite ...      (needs <model>.in next to each model, see make_inputs.py)
# ARENA_KB= on-chip tensor memory (default: all that is free), MCYC= cycle limit, JOBS= simulators at a time, SDRAM=1: the model in SDRAM, and tensors that
# do not fit on the chip
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); N=$ROOT/build/npu
one() {
  local m n d ref image sim=$N/soc_sim v fv
  m=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); n=$(basename "$m" .tflite)${SDRAM:+_sdram}; d=$N/bench/$n; image=${m%.tflite}.in ref=$m
  mkdir -p "$d/fw"; : > "$d/empty"
  if grep -aq TFLite_Detection_PostProcess "$m"; then          # most files lack its output shapes
    fix() { "$ROOT/build/npu_venv/bin/python" "$ROOT/npu_soc/model/fix_model.py" "$@" > /dev/null; }
    fix "$m" "$d/reference.tflite" && fix "$m" "$d/model.tflite" --int8 || return 1
    m=$d/model.tflite ref=$d/reference.tflite
  fi
  v=(APP=bench IMAGE="$image" ARENA_KB="${ARENA_KB:-0}") fv=(MODEL="$m")
  [ -n "${SDRAM:-}" ] && { sim=$N/soc_dram_sim; fv=(MODEL="$d/empty" IMAGE="$d/empty" OPS_MODEL="$m" SOC="$sim" XDEFS="-DMODEL_IN_SDRAM=$(($(wc -c < "$m"))) -DINPUT_IN_SDRAM=$(($(wc -c < "$image")))"); }
  { make -s -C "$ROOT/npu_soc/sw" fw "${v[@]}" "${fv[@]}" OUT="$d/fw" && make -s -C "$ROOT/npu_soc/sw" host "${v[@]}" ARENA_KB=0 MODEL="$ref" H="$d/host"; } > "$d/build.log" 2>&1 \
    || { echo "$n: build failed, see $d/build.log"; return 1; }
  cd "$d/fw" && rm -f ./*.init && ln -sf "$sim/gateware/npu_soc_mem.init" . && "$d/host/bench" > ../ref.txt || return 1
  if [ -n "${SDRAM:-}" ]; then
    cat "$m" > "$d/sdram.bin" && truncate -s %16 "$d/sdram.bin" && cat "$image" >> "$d/sdram.bin"
    "$ROOT/npu_soc/sim/sdram_image.sh" "$d/sdram.bin" . || return 1
    rm "$d/sdram.bin"
  fi
  "$sim/obj/Vnpu_soc" -m "${MCYC:-400}" > ../soc.txt 2> ../sim.txt || { echo "$n: simulation failed: $(tail -1 ../sim.txt)"; tail -3 ../soc.txt; return 1; }
  grep -q '^done status 0' ../soc.txt || { echo "$n: did not finish: $(tail -1 ../soc.txt)"; return 1; }
  if diff <(grep -E '^(crc|done)' ../ref.txt) <(grep -E '^(crc|done)' ../soc.txt) > ../diff.txt; then
    echo "$n: bit-exact; $(grep '^time' ../soc.txt); $(grep '^model' ../soc.txt); $(grep '^tensors' ../soc.txt)"
  else echo "$n: MISMATCH"; cat ../diff.txt; return 1; fi
}
rc=0; pids=()
for m in "$@"; do
  one "$m" & pids+=($!)
  if [ ${#pids[@]} -ge "${JOBS:-3}" ]; then wait "${pids[0]}" || rc=1; pids=("${pids[@]:1}"); fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done; exit $rc
