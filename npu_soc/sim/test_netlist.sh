#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The coprocessor as a synthesis tool understands it: Yosys reads the RTL, infers registers and memories and writes the netlist back as
# Verilog; the bit-exact tests then run on that netlist. Two independent tools (Yosys, Verilator) must agree on what the source means:
# finds code that simulates well and becomes something else on an FPGA (signs and widths, latches, memories with other read timing).
#   [N=16 CORES=4 ...] test_netlist.sh [random operators per seed] [random graphs per seed]
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); S=$ROOT/npu_soc/sim; n=${1:-500}; g=${2:-20}
. "$S/cop_config.sh"; export N CORES RQ KB WAW XB BANKS MAXB OST PAW COP=1
O=$ROOT/build/npu; D=$O/netlist/$COP_TAG; mkdir -p "$D"
cat > "$D/run.ys" <<Y
read_verilog -sv -defer $(ls "$ROOT"/npu_soc/rtl/cop/npu_*.v | tr '\n' ' ') $ROOT/npu_soc/rtl/npu_requant.v
hierarchy -top npu_cop -chparam N $N -chparam CORES $CORES -chparam RQ $RQ -chparam KB $KB -chparam WAW $WAW -chparam XB $XB -chparam BANKS $BANKS -chparam MAXB $MAXB -chparam OST $OST -chparam PAW $PAW
rename -top npu_cop
proc
check -assert
select -assert-none t:\$dlatch t:\$adlatch t:\$dlatchsr
flatten
opt -full
wreduce
peepopt
share
opt -full
memory -nomap
opt -full
check -assert
stat
write_verilog -noattr $D/netlist.v
Y
yosys -q -l "$D/yosys.log" "$D/run.ys" > "$D/err.txt" 2>&1 || { tail -5 "$D/err.txt"; echo "FAILED: $COP_TAG netlist"; exit 1; }
export COP_NETLIST=$D/netlist.v COP_VARIANT=net
. "$S/cop_config.sh"
wait_all() { local rc=0 p; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }
"$S/build_cop.sh" & a=$!; "$S/build_unit.sh" & wait_all $a $! || exit 1
pids=()
for s in 1 2; do "$O/cop/$COP_TAG/obj/Vnpu_cop" $s & pids+=($!); done
"$O/unit_cop/$COP_TAG/obj/Vnpu_cop" 1 "$n" & pids+=($!)
"$O/unit_cop/$COP_TAG/obj/Vnpu_cop" 2 "$g" graphs & pids+=($!)
wait_all "${pids[@]}" && echo "PASS: $COP_TAG, $(wc -l < "$D/netlist.v" | tr -d ' ') lines of netlist" || { echo "FAILED: $COP_TAG"; exit 1; }
