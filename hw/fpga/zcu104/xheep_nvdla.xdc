# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# X-HEEP + NVDLA nv_small on ZCU104: clocks and clock-domain crossings.
# Pins come from X-HEEP's constraints/zcu104/pin_assign.xdc (same top-level port names).

## 300 MHz differential system clock (X-HEEP's own flow gets this from its clocking-wizard IP)
create_clock -period 3.333 -name clk_300mhz [get_ports clk_300mhz_p]

## MMCM outputs (auto-derived; renamed for readable reports)
##   clk_sys = 15 MHz  : X-HEEP, NVDLA CSB, tensor-memory CPU port (OBI side)
##   clk_dla = 100 MHz : NVDLA core, DBB slave, 2 MiB URAM tensor memory
create_generated_clock -name clk_sys [get_pins i_mmcm/CLKOUT0]
create_generated_clock -name clk_dla [get_pins i_mmcm/CLKOUT1]

## clk_sys <-> clk_dla crossings, all asynchronous by design:
##   * NVDLA csb_master async FIFOs (Gray-coded pointers) and its interrupt synchroniser
##   * dla_obi_cdc_port: req/ack toggle handshake, payload held stable while the toggle crosses
##   * dla_rstgen: reset synchronisers (ASYNC_REG)
## Bound the datapath to one fast-clock period instead of cutting it with clock groups,
## so Gray-code skew and handshake payload stay within one destination cycle.
set_max_delay -datapath_only -from [get_clocks clk_sys] -to [get_clocks clk_dla] 10.000
set_max_delay -datapath_only -from [get_clocks clk_dla] -to [get_clocks clk_sys] 10.000
