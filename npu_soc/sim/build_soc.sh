#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Generate the SoC with a fast UART and build the full-system simulator: $SOC_SIM/obj/Vnpu_soc
# Arguments go to npu_soc.py (e.g. --sdram --sdram-init model.bin); SOC_SIM selects the output directory.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); B=${SOC_SIM:-$ROOT/build/npu/soc_sim}; LX=$ROOT/third_party/litex
"$LX/.venv/bin/python" "$ROOT/npu_soc/soc/npu_soc.py" --baudrate 6250000 --output-dir "$B" "$@" > "$B.log" 2>&1 || { tail -20 "$B.log"; exit 1; }
CPU=$(grep -o '[^ ]*VexRiscv[A-Za-z_]*\.v' "$B/gateware/npu_soc.qsf" | tr -d '"{}' | head -1)
# gateware/ is the working directory of the generated Verilog's $readmemh files
cd "$B/gateware"
verilator --cc --exe --build -j 8 -O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD --timescale 1ns/1ps ${VFLAGS:-} \
  -Mdir "$B/obj" --top npu_soc -CFLAGS "-O3" npu_soc.v "$CPU" "$ROOT"/npu_soc/rtl/npu_{core,requant,tcm}.v "$ROOT/npu_soc/sim/tb_soc.cpp" > "$B/build.log" 2>&1 \
  || { grep -n "rror" "$B/build.log" | head -20; exit 1; }
