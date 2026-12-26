// SPDX-License-Identifier: Apache-2.0
// npu_lbuf: local buffer of one engine, N bytes per access at ANY byte address, read data 4 cycles after the request.
//
// Five users share two RAM ports. Port A: load DMA (writes), core results, store DMA (reads). Port B: core operands, weight loader.
// The memory is split into BANKS by the upper address bits, so users of one port only collide when they touch the same bank;
// then the order above decides and the loser waits for its ack. The core's operand reads and the load DMA never wait.
module npu_lbuf #(
    parameter N     = 8,
    parameter KB    = 512,                         // power of two
    parameter BANKS = 4,                           // power of two, at least 2
    parameter AW    = 20
) (
    input  wire           clk,
    input  wire           dl_en,                   // load DMA
    input  wire [N-1:0]   dl_be,
    input  wire [AW-1:0]  dl_addr,
    input  wire [8*N-1:0] dl_data,
    input  wire           w_en,                    // core results
    input  wire [N-1:0]   w_be,
    input  wire [AW-1:0]  w_addr,
    input  wire [8*N-1:0] w_data,
    output wire           w_ack,
    input  wire           s_en,                    // store DMA
    input  wire [AW-1:0]  s_addr,
    output wire           s_ack,
    output wire [8*N-1:0] s_data,
    input  wire           r_en,                    // core operands
    input  wire [AW-1:0]  r_addr,
    output wire [8*N-1:0] r_data,
    input  wire           p_en,                    // weight loader
    input  wire [AW-1:0]  p_addr,
    output wire           p_ack,
    output wire [8*N-1:0] p_data
);
  localparam LN = $clog2(N), RW = $clog2(KB * 1024 / N), BB = $clog2(BANKS), DW = RW - BB, TOP = LN + RW;

  // banks of the first and the last byte of an access
  wire [AW-1:0] dl_l = dl_addr + (N - 1), w_l = w_addr + (N - 1), s_l = s_addr + (N - 1), r_l = r_addr + (N - 1), p_l = p_addr + (N - 1);
  wire [BB-1:0] dl0 = dl_addr[TOP-1-:BB], dl1 = dl_l[TOP-1-:BB], w0 = w_addr[TOP-1-:BB], w1 = w_l[TOP-1-:BB], s0 = s_addr[TOP-1-:BB], s1 = s_l[TOP-1-:BB];
  wire [BB-1:0] r0 = r_addr[TOP-1-:BB], r1 = r_l[TOP-1-:BB], p0 = p_addr[TOP-1-:BB], p1 = p_l[TOP-1-:BB];
  wire dl_w = (dl0 == w0) || (dl0 == w1) || (dl1 == w0) || (dl1 == w1);
  wire dl_s = (dl0 == s0) || (dl0 == s1) || (dl1 == s0) || (dl1 == s1);
  wire w_s  = (w0 == s0) || (w0 == s1) || (w1 == s0) || (w1 == s1);
  wire r_p  = (r0 == p0) || (r0 == p1) || (r1 == p0) || (r1 == p1);
  assign w_ack = w_en && !(dl_en && dl_w);
  assign s_ack = s_en && !(dl_en && dl_s) && !(w_en && w_s);
  assign p_ack = p_en && !(r_en && r_p);

  wire dl_e, w_e, s_e, r_e, p_e;
  wire [N*RW-1:0] dl_r, w_r, s_r, r_r, p_r;        // row per byte lane
  wire [N-1:0] dl_we, w_we;
  wire [8*N-1:0] dl_d, w_d;
  reg  [8*N-1:0] s_q, r_q, p_q;
  npu_lbuf_port #(.N(N), .RW(RW), .AW(AW)) i_dl (.clk(clk), .en(dl_en), .be(dl_be), .addr(dl_addr), .wdata(dl_data), .e(dl_e), .row(dl_r), .we(dl_we), .d(dl_d), .q({8*N{1'b0}}), .rdata());
  npu_lbuf_port #(.N(N), .RW(RW), .AW(AW)) i_w (.clk(clk), .en(w_ack), .be(w_be), .addr(w_addr), .wdata(w_data), .e(w_e), .row(w_r), .we(w_we), .d(w_d), .q({8*N{1'b0}}), .rdata());
  npu_lbuf_port #(.N(N), .RW(RW), .AW(AW)) i_s (.clk(clk), .en(s_ack), .be({N{1'b0}}), .addr(s_addr), .wdata({8*N{1'b0}}), .e(s_e), .row(s_r), .we(), .d(), .q(s_q), .rdata(s_data));
  npu_lbuf_port #(.N(N), .RW(RW), .AW(AW)) i_r (.clk(clk), .en(r_en), .be({N{1'b0}}), .addr(r_addr), .wdata({8*N{1'b0}}), .e(r_e), .row(r_r), .we(), .d(), .q(r_q), .rdata(r_data));
  npu_lbuf_port #(.N(N), .RW(RW), .AW(AW)) i_p (.clk(clk), .en(p_ack), .be({N{1'b0}}), .addr(p_addr), .wdata({8*N{1'b0}}), .e(p_e), .row(p_r), .we(), .d(), .q(p_q), .rdata(p_data));

  genvar i, b;
  generate
    for (i = 0; i < N; i = i + 1) begin : g_lane
      wire [RW-1:0] dlx = dl_r[i*RW+:RW], wx = w_r[i*RW+:RW], sx = s_r[i*RW+:RW], rx = r_r[i*RW+:RW], px = p_r[i*RW+:RW];
      wire [8*BANKS-1:0] aq, bq;
      reg [BB-1:0] sb, rb, pb;
      for (b = 0; b < BANKS; b = b + 1) begin : g_bank
        wire hl = dl_e && (dlx[RW-1-:BB] == b), hw = w_e && (wx[RW-1-:BB] == b), hs = s_e && (sx[RW-1-:BB] == b);
        wire hr = r_e && (rx[RW-1-:BB] == b), hp = p_e && (px[RW-1-:BB] == b);
        npu_ram_rw_r #(.AW(DW)) i_ram (.clk(clk),
            .a_en(hl || hw || hs), .a_we((hl && dl_we[i]) || (hw && w_we[i])), .a_addr(hl ? dlx[DW-1:0] : hw ? wx[DW-1:0] : sx[DW-1:0]),
            .a_d(hl ? dl_d[i*8+:8] : w_d[i*8+:8]), .a_q(aq[b*8+:8]),
            .b_en(hr || hp), .b_addr(hr ? rx[DW-1:0] : px[DW-1:0]), .b_q(bq[b*8+:8]));
      end
      always @(posedge clk) begin
        sb <= sx[RW-1-:BB]; rb <= rx[RW-1-:BB]; pb <= px[RW-1-:BB];
        s_q[i*8+:8] <= aq[sb*8+:8];
        r_q[i*8+:8] <= bq[rb*8+:8];
        p_q[i*8+:8] <= bq[pb*8+:8];
      end
    end
  endgenerate
endmodule

// One user: a row address per byte lane and the rotation of the data, so that an access may start at any byte.
module npu_lbuf_port #(parameter N = 8, parameter RW = 16, parameter AW = 20) (
    input  wire            clk, en,
    input  wire [N-1:0]    be,
    input  wire [AW-1:0]   addr,
    input  wire [8*N-1:0]  wdata,
    output reg             e,
    output wire [N*RW-1:0] row,
    output reg  [N-1:0]    we,
    output reg  [8*N-1:0]  d,
    input  wire [8*N-1:0]  q,                      // two cycles after e
    output reg  [8*N-1:0]  rdata
);
  localparam LN = $clog2(N);
  reg [RW-1:0] r0, r1;
  reg [LN-1:0] o0, o1, o2;
  wire [16*N-1:0] d2 = {wdata, wdata}, q2 = {q, q};
  wire [2*N-1:0] b2 = {be, be};
  wire [LN:0] back = N - addr[LN-1:0];
  always @(posedge clk) begin
    e  <= en;
    we <= en ? b2[back +: N] : {N{1'b0}};
    d  <= d2[back * 8 +: 8*N];
    r0 <= addr[LN+:RW];
    r1 <= addr[LN+:RW] + 1'b1;
    o0 <= addr[LN-1:0]; o1 <= o0; o2 <= o1;
    rdata <= q2[o2 * 8 +: 8*N];
  end
  genvar i;
  generate for (i = 0; i < N; i = i + 1) begin : g_row assign row[i*RW+:RW] = (i < o0) ? r1 : r0; end endgenerate
endmodule

// One byte lane of one bank: a read/write port and a read port.
module npu_ram_rw_r #(parameter AW = 14) (
    input  wire          clk, a_en, a_we, b_en,
    input  wire [AW-1:0] a_addr, b_addr,
    input  wire [7:0]    a_d,
    output reg  [7:0]    a_q, b_q
);
  (* ram_style = "block" *) reg [7:0] mem[0:(1<<AW)-1];
  always @(posedge clk) if (a_en) begin
    if (a_we) mem[a_addr] <= a_d;
    a_q <= mem[a_addr];
  end
  always @(posedge clk) if (b_en) b_q <= mem[b_addr];
endmodule
