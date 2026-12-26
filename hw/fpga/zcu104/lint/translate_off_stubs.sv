// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// Modules instantiated only inside `// synopsys translate_off` regions of NVDLA (e.g.
// vlibs/NV_CLK_gate_power.v). Vivado and Yosys skip those regions; Verilator does not, so the
// lint run needs a definition. The Vivado project does not include this file.
// verilator lint_off UNUSEDSIGNAL
// verilator lint_off UNUSEDPARAM
module nv_assert_no_x #(
    parameter severity_level = 0,
    parameter width = 1,
    parameter options = 0,
    parameter msg = ""
) (
    input logic clk,
    input logic reset_,
    input logic start_event,
    input logic [width-1:0] test_expr
);
endmodule
