# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# Synthesis, implementation, bitstream and reports for the project made by create_project.tcl.
#   vivado -mode batch -source hw/fpga/zcu104/build_bitstream.tcl [-tclargs <jobs>]
# Outputs (build/fpga/zcu104/):
#   xheep_nvdla_zcu104.bit / .bin     bitstream (+ flash image)
#   reports/{utilization,utilization_hier,timing_summary,clock_interaction,cdc,power}.rpt
#   reports/summary.txt               resource / timing digest used by docs/spec_evaluation.md
set ROOT [file normalize [file join [file dirname [file normalize [info script]]] ../../..]]
set OUT  "$ROOT/build/fpga/zcu104"
set JOBS [expr {[llength $argv] > 0 ? [lindex $argv 0] : 8}]
file mkdir "$OUT/reports"

open_project "$OUT/vivado/xheep_nvdla_zcu104.xpr"

if {[get_property PROGRESS [get_runs synth_1]] != "100%" || [get_property NEEDS_REFRESH [get_runs synth_1]]} {
  reset_run synth_1
  launch_runs synth_1 -jobs $JOBS
  wait_on_run synth_1
}
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
  puts "ERROR: synthesis failed, see $OUT/vivado/xheep_nvdla_zcu104.runs/synth_1/runme.log"
  exit 1
}
open_run synth_1
report_utilization -hierarchical -hierarchical_depth 5 -file "$OUT/reports/synth_utilization_hier.rpt"
# The tensor memory must be UltraRAM; anything else means the RAM_STYLE did not take.
set uram [llength [get_cells -hierarchical -filter {REF_NAME =~ URAM288*}]]
puts "INFO: URAM288 cells after synthesis: $uram (expected 64 for the 2 MiB tensor memory)"
close_design

launch_runs impl_1 -to_step write_bitstream -jobs $JOBS
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
  puts "ERROR: implementation failed, see $OUT/vivado/xheep_nvdla_zcu104.runs/impl_1/runme.log"
  exit 1
}

open_run impl_1
report_utilization                                        -file "$OUT/reports/utilization.rpt"
report_utilization -hierarchical -hierarchical_depth 5    -file "$OUT/reports/utilization_hier.rpt"
report_timing_summary -max_paths 20 -report_unconstrained -file "$OUT/reports/timing_summary.rpt"
report_clock_interaction -delay_type min_max              -file "$OUT/reports/clock_interaction.rpt"
report_cdc -details                                       -file "$OUT/reports/cdc.rpt"
report_power                                              -file "$OUT/reports/power.rpt"

set top [get_property top [current_fileset]]
set dir [get_property DIRECTORY [get_runs impl_1]]
file copy -force "$dir/$top.bit" "$OUT/xheep_nvdla_zcu104.bit"
if {[file exists "$dir/$top.bin"]} { file copy -force "$dir/$top.bin" "$OUT/xheep_nvdla_zcu104.bin" }

# digest
set fh [open "$OUT/reports/summary.txt" w]
set wns [get_property STATS.WNS [get_runs impl_1]]
set whs [get_property STATS.WHS [get_runs impl_1]]
puts $fh "WNS $wns ns, WHS $whs ns"
foreach clk {clk_sys clk_dla} {
  set p [get_property PERIOD [get_clocks $clk]]
  set slack [get_property SLACK [get_timing_paths -to [get_clocks $clk] -max_paths 1 -nworst 1 -setup]]
  if {$slack eq ""} {
    puts $fh "$clk period $p ns: no constrained paths"
  } else {
    puts $fh [format "%s period %.3f ns, worst setup slack %.3f ns, fmax ~ %.1f MHz" $clk $p $slack \
              [expr {1000.0 / ($p - $slack)}]]
  }
}
set rpt [open "$OUT/reports/utilization.rpt" r]
foreach line [split [read $rpt] "\n"] {
  if {[regexp {^\|\s*(CLB LUTs|CLB Registers|CARRY8|Block RAM Tile|URAM|DSPs|BUFGCE|MMCM)\s*\|} $line]} {
    puts $fh $line
  }
}
close $rpt
set prpt [open "$OUT/reports/power.rpt" r]
foreach line [split [read $prpt] "\n"] {
  if {[regexp {^\|\s*(Total On-Chip Power|Dynamic|Device Static)} $line]} { puts $fh $line }
}
close $prpt
close $fh
puts [exec cat "$OUT/reports/summary.txt"]
if {$wns < 0 || $whs < 0} {
  puts "WARNING: timing not met (WNS $wns, WHS $whs): see $OUT/reports/timing_summary.rpt"
}
puts "bitstream: $OUT/xheep_nvdla_zcu104.bit"
