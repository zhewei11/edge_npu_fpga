#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Vision on a large coprocessor and 1 kHz control on a small one, both on the same DRAM (two_npus.cc, docs/npu_applications.md): the time of every
# control step alone, while the vision NPU computes without a pause, and next to one that only moves data, for different memories.
#   run_two.sh vision.tflite control.tflite [frames per hop of the control network]
# Sizes: vision 4 x 16 x 16 (BIG="N=16 CORES=4 KB=256 XB=16"), control 8 x 8 (SMALL="N=8")   PERIOD= cycles between two steps   HOPS= steps
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); S=$ROOT/npu_soc/sim; O=$ROOT/build/npu; B=$O/two; mkdir -p "$B"
BIG=${BIG:-N=16 CORES=4 KB=256 XB=16}; SMALL=${SMALL:-N=8}; f=${3:-1}
abs() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
vision=$(abs "$1"); control=$(abs "$2"); v=$(basename "$vision" .tflite); c=$(basename "$control" .tflite)
V=$(verilator --getenv VERILATOR_ROOT)/include
engine() { (                                             # <prefix> <size>
  export $2; . "$S/cop_config.sh"
  verilator --cc -O3 --x-assign fast -Wno-fatal -Wno-WIDTH --prefix "$1" -Mdir "$B/$1" --top npu_cop "${COP_RTL[@]}" && make -s -j "${BUILD_JOBS:-4}" -C "$B/$1" -f "$1.mk" OPT_FAST="-O3" "lib$1.a" libverilated.a ); }
record() {
  ( export $BIG; "$S/run_cop.sh" "$vision" && . "$S/cop_config.sh" && COP_RECORD=$B/$v.rec COP_FRAMES=2 "$O/bench_cop/$COP_TAG/$v/bench" > "$B/$v.txt" ) || return 1
  ( export $SMALL HOPS=70; "$S/run_stream.sh" "$control" "$f" && . "$S/cop_config.sh" && LISTS=0 COP_RECORD=$B/$c.rec "$O/stream/$COP_TAG/stream_test" "$O/stream/$c/net.stream" "${control%.tflite}.in" "$O/stream/$c/reference.bin" "$f" > "$B/$c.txt" ) || return 1
}
if [ -z "${KEEP:-}" ]; then
  engine Vbig "$BIG" > "$B/big.log" 2>&1 & a=$!; engine Vsmall "$SMALL" > "$B/small.log" 2>&1 & b=$!
  wait $a && wait $b || { grep -h "rror" "$B"/{big,small}.log | head; exit 1; }
  c++ -O2 -std=c++17 -w -I"$ROOT/npu_soc/sw" -I"$B/Vbig" -I"$B/Vsmall" -I"$V" -I"$V/vltstd" -o "$B/two_npus" "$S/two_npus.cc" "$B/Vbig/libVbig.a" "$B/Vsmall/libVsmall.a" "$B/Vbig/libverilated.a" || exit 1
  record > "$B/record.log" 2>&1 || { tail -5 "$B/record.log"; exit 1; }
fi
# the second frame: the first one also loads what stays on the chip
first=$(( $(grep -o '[0-9]* lists' "$B/$v.txt" | head -1 | cut -d' ' -f1) / 2 ))
p=${PERIOD:-25000}; h=${HOPS:-40}
run() { nice -n 5 "$B/two_npus" "$@"; }
echo "$v (vision) and $c (control), $f frames per hop, a step every $p cycles"
pids=(); n=0
go() { run "$@" > "$B/out$n.txt" & pids+=($!); n=$((n + 1)); [ $((n % ${JOBS:-4})) != 0 ] || { for q in "${pids[@]}"; do wait "$q" || rc=1; done; pids=(); }; }
rc=0
go "$B/$v.rec" "$first" - 0 0 1000 0 40 fifo                               # each one alone, no limit but the latency
go - 0 "$B/$c.rec" "$p" "$h" 1000 0 40 fifo
for m in "120 2 40" "32 2 40" "16 2 40"; do for o in fifo turns small; do go "$B/$v.rec" "$first" "$B/$c.rec" "$p" "$h" $m $o; done; done
hog=$n                                                     # the worst neighbour: it only moves data, as fast as it can
for m in "32 2 40" "16 2 40"; do for o in fifo turns small; do go hog 0 "$B/$c.rec" "$p" "$h" $m $o; done; done
for q in ${pids[@]+"${pids[@]}"}; do wait "$q" || rc=1; done
for i in $(seq 0 $((n - 1))); do [ $i != $hog ] || echo "a neighbour that only moves data:"; cat "$B/out$i.txt"; done; exit $rc
