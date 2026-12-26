#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Full-system check: run the firmware on the simulated SoC and compare every result line with the PC
# reference (upstream TFLite Micro kernels). One simulator per frame, in parallel.
#   run_soc.sh <fw dir> [frame.rgb ...]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); N=$ROOT/build/npu; FW=$(cd "$1" && pwd); shift
[ -f "$FW/tcm7.hex" ] && [ ! "$FW/tcm7.hex" -ot "$FW/fw.elf" ] || { echo "$FW: no up-to-date firmware image"; exit 1; }
pids=(); names=()
run() {  # name [frame]
  local d=$FW/run_$1; mkdir -p "$d"; ln -sf "$FW"/tcm?.hex "$N/soc_sim/gateware/npu_soc_mem.init" "$d/"
  if [ $# -gt 1 ]; then (printf I; cat "$2") | "$N/host/app" > "$d/ref.txt"; else "$N/host/app" < /dev/null > "$d/ref.txt"; fi
  (cd "$d" && "$N/soc_sim/obj/Vnpu_soc" "${@:2}" > soc.txt 2> sim.txt) & pids+=($!); names+=("$1")
}
if [ $# = 0 ]; then run builtin; else for f in "$@"; do run "$(basename "$f" .rgb)" "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"; done; fi
rc=0
for i in "${!pids[@]}"; do
  d=$FW/run_${names[$i]}; wait "${pids[$i]}" || { echo "${names[$i]}: simulator failed: $(tail -2 "$d/sim.txt" "$d/soc.txt")"; rc=1; continue; }
  if diff <(grep -E '^(face|crc|done)' "$d/ref.txt") <(grep -E '^(face|crc|done)' "$d/soc.txt") > "$d/diff.txt"; then
    echo "${names[$i]}: bit-exact with the PC reference, $(grep -c '^crc' "$d/soc.txt") frames, $(cat "$d/sim.txt")"
  else echo "${names[$i]}: MISMATCH"; cat "$d/diff.txt"; rc=1; fi
done
exit $rc
