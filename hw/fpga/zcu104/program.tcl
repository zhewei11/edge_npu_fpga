# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# Program the ZCU104 PL over the on-board USB-JTAG (J164).
#   vivado -mode batch -source hw/fpga/zcu104/program.tcl [-tclargs <bitfile> [<hw_server url>]]
set ROOT [file normalize [file join [file dirname [file normalize [info script]]] ../../..]]
set bit [expr {[llength $argv] > 0 ? [lindex $argv 0] : "$ROOT/build/fpga/zcu104/xheep_nvdla_zcu104.bit"}]
set url [expr {[llength $argv] > 1 ? [lindex $argv 1] : "localhost:3121"}]
if {![file exists $bit]} { puts "ERROR: $bit not found (run build_bitstream.tcl)"; exit 1 }

open_hw_manager
connect_hw_server -url $url
open_hw_target
set dev [lindex [get_hw_devices xczu7*] 0]
if {$dev eq ""} { puts "ERROR: no XCZU7 device on the JTAG chain: [get_hw_devices]"; exit 1 }
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
refresh_hw_device $dev
puts "programmed $dev with $bit"
close_hw_target
disconnect_hw_server
