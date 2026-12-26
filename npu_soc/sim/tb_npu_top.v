// SPDX-License-Identifier: Apache-2.0
// Unit-test top: NPU core on port B of the shared memory, testbench on port A.
module tb_npu_top (
    input  wire        clk, rst,
    input  wire        reg_we, input wire [4:0] reg_addr, input wire [31:0] reg_wdata, output wire [31:0] reg_rdata,
    output wire        busy_o, irq_o,
    input  wire        a_en, a_we, input wire [19:0] a_addr, input wire [31:0] a_wdata, output wire [31:0] a_rdata
);
  wire en, we; wire [7:0] be; wire [19:0] ad; wire [63:0] wd, rd;
  npu_core i_core (.clk(clk), .rst(rst), .reg_we(reg_we), .reg_addr(reg_addr), .reg_wdata(reg_wdata), .reg_rdata(reg_rdata),
                   .busy_o(busy_o), .irq_o(irq_o), .mem_en(en), .mem_we(we), .mem_be(be), .mem_addr(ad), .mem_wdata(wd), .mem_rdata(rd));
  npu_tcm #(.KB(256)) i_mem (.clk(clk), .a_en(a_en), .a_we(a_we), .a_be(4'hf), .a_addr(a_addr), .a_wdata(a_wdata), .a_rdata(a_rdata),
                             .b_en(en), .b_we(we), .b_be(be), .b_addr(ad), .b_wdata(wd), .b_rdata(rd));
endmodule
