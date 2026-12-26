// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// Port-compatible stand-ins for the Xilinx primitives / IP used by the ZCU104 top, so the exact
// Vivado source set can be elaborated by Verilator (lint_fpga_top.py) on a machine without
// Vivado. Behaviour is only approximate; never used for synthesis or simulation sign-off.
// verilator lint_off UNUSEDSIGNAL
// verilator lint_off UNDRIVEN
module IBUFDS (input logic I, input logic IB, output logic O);
  assign O = I;
endmodule

module BUFG (input logic I, output logic O);
  assign O = I;
endmodule

module BUFGMUX (input logic S, input logic I0, input logic I1, output logic O);
  assign O = S ? I1 : I0;
endmodule

module BUFG_FABRIC (input logic I, output logic O);
  assign O = I;
endmodule

module IOBUF (input logic T, input logic I, output logic O, inout wire IO);
  assign IO = T ? 1'bz : I;
  assign O  = IO;
endmodule

module MMCME4_BASE #(
    parameter real    CLKIN1_PERIOD    = 0.0,
    parameter int     DIVCLK_DIVIDE    = 1,
    parameter real    CLKFBOUT_MULT_F  = 5.0,
    parameter real    CLKOUT0_DIVIDE_F = 1.0,
    parameter int     CLKOUT1_DIVIDE   = 1
) (
    input  logic CLKIN1, CLKFBIN, PWRDWN, RST,
    output logic CLKFBOUT, CLKFBOUTB,
    output logic CLKOUT0, CLKOUT0B, CLKOUT1, CLKOUT1B, CLKOUT2, CLKOUT2B, CLKOUT3, CLKOUT3B,
    output logic CLKOUT4, CLKOUT5, CLKOUT6, LOCKED
);
  assign {CLKFBOUT, CLKOUT0, CLKOUT1} = {3{CLKIN1}};
  assign {CLKFBOUTB, CLKOUT0B, CLKOUT1B, CLKOUT2, CLKOUT2B, CLKOUT3, CLKOUT3B} = '0;
  assign {CLKOUT4, CLKOUT5, CLKOUT6} = '0;
  assign LOCKED = !RST && !PWRDWN;
endmodule

// X-HEEP generate_sram.tcl: blk_mem_gen, 32-bit x 8192, byte write enable, 1-cycle read
module xilinx_mem_gen_8192 (
    input  logic        clka, ena,
    input  logic [ 3:0] wea,
    input  logic [12:0] addra,
    input  logic [31:0] dina,
    output logic [31:0] douta
);
  logic [31:0] m[8192];
  always_ff @(posedge clka) if (ena) begin
    for (int i = 0; i < 4; i++) if (wea[i]) m[addra][i*8+:8] <= dina[i*8+:8];
    douta <= m[addra];
  end
endmodule

module xilinx_mem_gen_llc_cache (
    input  logic        clka, ena,
    input  logic [ 3:0] wea,
    input  logic [11:0] addra,
    input  logic [31:0] dina,
    output logic [31:0] douta
);
  logic [31:0] m[4096];
  always_ff @(posedge clka) if (ena) begin
    for (int i = 0; i < 4; i++) if (wea[i]) m[addra][i*8+:8] <= dina[i*8+:8];
    douta <= m[addra];
  end
endmodule
