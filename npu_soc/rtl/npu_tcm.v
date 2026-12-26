// SPDX-License-Identifier: Apache-2.0
// npu_tcm: on-chip memory shared by the CPU (32-bit port) and the NPU (64-bit port).
//
// Eight byte-wide true-dual-port banks. On the NPU port every bank gets its own row address, so a
// 64-bit access may start at ANY byte address and still completes in one access. That is what lets
// the NPU work directly on TFLite's packed NHWC / OHWI tensors (channel counts such as 28 or 42).
//
// Port A (CPU): read data 1 cycle after a_en. Port B (NPU): read data B_LAT = 4 cycles after b_en.
module npu_tcm #(
    parameter KB        = 768,
    parameter AW        = 20,              // byte address width
    parameter INIT_BASE = ""               // "<base>0.hex" .. "<base>7.hex", one byte per row
) (
    input  wire          clk,
    input  wire          a_en,
    input  wire          a_we,
    input  wire [3:0]    a_be,
    input  wire [AW-1:0] a_addr,
    input  wire [31:0]   a_wdata,
    output wire [31:0]   a_rdata,
    input  wire          b_en,
    input  wire          b_we,
    input  wire [7:0]    b_be,
    input  wire [AW-1:0] b_addr,
    input  wire [63:0]   b_wdata,
    output reg  [63:0]   b_rdata
);
  localparam RW = AW - 3;

  reg a_hi;
  always @(posedge clk) if (a_en) a_hi <= a_addr[2];

  // stage 0: per-bank row and rotated write data
  reg [RW-1:0] row, row1;
  reg [2:0]    off0, off1, off2;
  reg [63:0]   wd;
  reg [7:0]    be;
  reg          en0;
  wire [127:0] wd_dbl = {b_wdata, b_wdata};
  wire [15:0]  be_dbl = {b_be, b_be};
  always @(posedge clk) begin
    row  <= b_addr[AW-1:3];
    row1 <= b_addr[AW-1:3] + 1'b1;
    off0 <= b_addr[2:0];
    off1 <= off0;
    off2 <= off1;
    wd   <= wd_dbl[(8 - b_addr[2:0]) * 8 +: 64];
    be   <= (b_en && b_we) ? be_dbl[(8 - b_addr[2:0]) +: 8] : 8'b0;
    en0  <= b_en;
  end

  wire [63:0] aq, bq;
  reg  [63:0] bq_r;
  genvar i;
  generate
    for (i = 0; i < 8; i = i + 1) begin : g_bank
      wire sel_a = a_en && (a_addr[2] == (i >= 4));
      npu_ram_tdp #(.DEPTH(KB * 128), .AW(RW), .INIT_BASE(INIT_BASE), .IDX(i)) i_ram (
          .clk(clk),
          .a_en(sel_a), .a_we(a_we && a_be[i%4]), .a_addr(a_addr[AW-1:3]), .a_d(a_wdata[(i%4)*8+:8]), .a_q(aq[i*8+:8]),
          .b_en(en0), .b_we(be[i]), .b_addr((i < off0) ? row1 : row), .b_d(wd[i*8+:8]), .b_q(bq[i*8+:8]));
    end
  endgenerate
  assign a_rdata = a_hi ? aq[63:32] : aq[31:0];

  wire [127:0] bq_dbl = {bq_r, bq_r};
  always @(posedge clk) begin
    bq_r    <= bq;                          // stage 2: RAM output register
    b_rdata <= bq_dbl[off2 * 8 +: 64];      // stage 3: rotate back
  end
endmodule

// Quartus/Vivado true-dual-port inference template (single clock, write-first).
module npu_ram_tdp #(
    parameter DEPTH = 1024, parameter AW = 10, parameter INIT_BASE = "", parameter IDX = 0
) (
    input  wire          clk,
    input  wire          a_en, a_we,
    input  wire [AW-1:0] a_addr,
    input  wire [7:0]    a_d,
    output reg  [7:0]    a_q,
    input  wire          b_en, b_we,
    input  wire [AW-1:0] b_addr,
    input  wire [7:0]    b_d,
    output reg  [7:0]    b_q
);
  localparam [7:0] DIGIT = "0" + IDX;
  reg [7:0] mem[0:DEPTH-1];
  initial if (INIT_BASE != "") $readmemh({INIT_BASE, DIGIT, ".hex"}, mem);
  always @(posedge clk) if (a_en) begin
    if (a_we) begin mem[a_addr] <= a_d; a_q <= a_d; end
    else a_q <= mem[a_addr];
  end
  always @(posedge clk) if (b_en) begin
    if (b_we) begin mem[b_addr] <= b_d; b_q <= b_d; end
    else b_q <= mem[b_addr];
  end
endmodule
