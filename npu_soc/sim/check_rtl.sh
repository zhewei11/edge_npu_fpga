#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Checks of the coprocessor's RTL that need no simulation (~15 s):
#   1. every tool has to accept it: Icarus Verilog as strict Verilog-2005 (the .v files), Verilator and Yosys are used by the other tests
#   2. proof (Yosys, z3) that a transfer never leaves its region, never crosses a 4 KB page, never makes a burst that is too long and never changes a
#      request that is waiting, for any base, size, offset, length, step and timing. With counters narrower than the real ones (24-bit addresses);
#      FULL=1: with the real ones (49-bit addresses, XB=16, ~7 min).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); R=$ROOT/npu_soc/rtl; O=$ROOT/build/npu/check_rtl; mkdir -p "$O"; rc=0
have() { command -v "$1" > /dev/null || { echo "$1 is not installed: skipped"; return 1; }; }
language() {
  local a=() q
  for q in "$@"; do a+=("-Pnpu_cop.$q"); done
  iverilog -g2005 -Wall -Wno-timescale -s npu_cop -t null ${a[@]+"${a[@]}"} "$R"/cop/*.v "$R/npu_requant.v" > "$O/iverilog.$$" 2>&1; q=$?
  if [ $q = 0 ] && [ ! -s "$O/iverilog.$$" ]; then echo "Verilog-2005: ok ($*)"; else cat "$O/iverilog.$$"; echo "Verilog-2005: FAILED ($*)"; return 1; fi
}
if have iverilog; then
  language N=8 || rc=1
  language N=8 CORES=2 RQ=2 KB=64 WAW=6 BANKS=2 MAXB=1 OST=1 || rc=1
  language N=16 CORES=4 RQ=16 KB=256 WAW=9 XB=16 || rc=1
  language N=32 CORES=1 RQ=32 KB=1024 WAW=9 XB=32 MAXB=128 PAW=64 || rc=1
fi
small="-set PAW 24 -set OW 23 -set LW 12 -set RW 8 -set EW 16"
prove() {                                          # XB MAXB widths
  local n=$O/dma_$1_$2${3:+s}
  yosys -q -p "read_verilog -formal -DFORMAL $R/cop/npu_dma.v; chparam -set XB $1 -set MAXB $2 $3 npu_dma_plan
    prep -top npu_dma_plan; async2sync; opt -full; dffunmap; write_smt2 -wires $n.smt2" > "$n.log" 2>&1 || { tail -3 "$n.log"; return 1; }
  yosys-smtbmc -s z3 --noprogress -t 3 "$n.smt2" > "$n.base" 2>&1 && grep -q 'Status: PASSED' "$n.base" &&
    yosys-smtbmc -s z3 --noprogress -i -t 3 "$n.smt2" > "$n.induction" 2>&1 && grep -q 'Status: PASSED' "$n.induction" &&
    echo "transfers stay in their region and follow the AXI rules: proved (XB=$1, MAXB=$2${3:+, narrow counters})" || { grep -h Assert "$n.base" "$n.induction"; echo "FAILED: XB=$1, MAXB=$2"; return 1; }
}
if have yosys-smtbmc && have z3; then
  pids=()
  for x in "8 16" "16 16" "32 16" "8 128"; do prove $x "$small" & pids+=($!); done
  if [ -n "${FULL:-}" ]; then prove 16 16 "" & pids+=($!); fi
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
fi
[ $rc = 0 ] && echo "PASS: RTL checks" || echo "FAILED: RTL checks"; exit $rc
