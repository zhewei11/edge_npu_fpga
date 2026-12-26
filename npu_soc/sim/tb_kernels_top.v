// SPDX-License-Identifier: Apache-2.0
// Top for tb_kernels.cpp: the NPU core on 1 MB of shared memory; the write port is visible to the testbench.
module tb_kernels_top (
    input  wire        clk, rst,
    input  wire        reg_we, input wire [4:0] reg_addr, input wire [31:0] reg_wdata, output wire [31:0] reg_rdata,
    output wire        busy_o, irq_o, wr_o, output wire [19:0] wr_addr_o
);
  wire en, we; wire [7:0] be; wire [19:0] ad; wire [63:0] wd, rd; wire [31:0] unused;
  assign wr_o = en & we;
  assign wr_addr_o = ad;
  npu_core i_core (.clk(clk), .rst(rst), .reg_we(reg_we), .reg_addr(reg_addr), .reg_wdata(reg_wdata), .reg_rdata(reg_rdata),
                   .busy_o(busy_o), .irq_o(irq_o), .mem_en(en), .mem_we(we), .mem_be(be), .mem_addr(ad), .mem_wdata(wd), .mem_rdata(rd));
  npu_tcm #(.KB(1024)) i_mem (.clk(clk), .a_en(1'b0), .a_we(1'b0), .a_be(4'h0), .a_addr(20'd0), .a_wdata(32'd0), .a_rdata(unused),
                              .b_en(en), .b_we(we), .b_be(be), .b_addr(ad), .b_wdata(wd), .b_rdata(rd));
endmodule
