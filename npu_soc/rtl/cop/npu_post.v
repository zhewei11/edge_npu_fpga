// SPDX-License-Identifier: Apache-2.0
// npu_post: from the lanes' INT32 results to words in the local buffer: bias, requantisation (RQ lanes per cycle) or table look-up,
// packing, result FIFO. A group of N results takes N / RQ cycles (raw INT32: 4); npu_seq starts groups no faster than that.
module npu_post #(
    parameter N   = 8,
    parameter RQ  = 8,                            // N, N / 2 or N / 4, at least 2
    parameter AW  = 20,
    parameter PEW = 8,
    parameter CR  = 32
) (
    input  wire            clk, rst,
    input  wire [31*32-1:0] exe,
    input  wire            half,
    input  wire            o_v,
    input  wire [32*N-1:0] o_val,
    input  wire [AW-1:0]   o_addr,
    input  wire [N-1:0]    o_mask,
    input  wire [5:0]      o_grp,
    input  wire            c_v,                   // copies and fills go straight to the FIFO
    input  wire [AW-1:0]   c_addr,
    input  wire [N-1:0]    c_mask,
    input  wire [8*N-1:0]  c_data,
    input  wire            tbl_v,                 // table pass: entry tbl_i of the ADD tables
    input  wire [7:0]      tbl_i,
    input  wire            pr_we, pr_table,       // from npu_loader
    input  wire [1:0]      pr_sel,
    input  wire [PEW-1:0]  pr_entry,
    input  wire [3:0]      pr_part,
    input  wire [8*N-1:0]  pr_data,
    output reg             w_en,
    output reg  [AW-1:0]   w_addr,
    output reg  [N-1:0]    w_be,
    output reg  [8*N-1:0]  w_data,
    input  wire            w_ack,
    output wire            pop
);
  localparam Q = N / 4, SUB = N / RQ, LS = (SUB == 1) ? 0 : $clog2(SUB), DWELL = 4 / SUB;        // raw: cycles per RQ lanes
  localparam CONV = 3'd0, DW = 3'd1, ADD = 3'd3;
  wire [2:0] mode = exe[32+:3];
  wire bias_null = exe[32+3], raw = exe[32+16], unary = exe[32+19], mul = exe[32+21], uni = exe[32+22], prelu = exe[32+26] && mul && (mode == ADD);
  wire signed [8:0] r_outoff = exe[20*32+16+:9];
  wire signed [7:0] r_min = exe[21*32+:8], r_max = exe[21*32+8+:8];
  wire [31:0] r_qmult = exe[22*32+:32], r_t1mult = exe[24*32+:32], r_t2mult = exe[25*32+:32];
  wire [5:0] r_qshift = exe[23*32+:6], r_t1shift = exe[26*32+16+:6], r_t2shift = exe[27*32+16+:6];
  wire signed [8:0] r_t1off = exe[26*32+:9], r_t2off = exe[27*32+:9];
  wire [4:0] r_tpre = exe[26*32+24+:5];
  wire is_mac = (mode == CONV) || (mode == DW), table_op = (mode == ADD) && !mul;

  // ================================================================= the group being processed, RQ lanes at a time
  reg h_v, h_new;
  reg [1:0] h_sub, h_dw;
  reg [32*N-1:0] h_val;
  reg [AW-1:0] h_addr;
  reg [N-1:0] h_mask;
  reg [5:0] h_grp;
  wire h_step = !raw || (h_dw == DWELL - 1);
  always @(posedge clk) begin
    h_new <= 1'b0;
    if (o_v) begin
      h_v <= 1'b1; h_new <= 1'b1; h_sub <= 0; h_dw <= 0;
      h_val <= o_val; h_addr <= o_addr; h_mask <= o_mask; h_grp <= o_grp;
    end else if (h_v) begin
      h_dw <= h_dw + 2'd1;
      if (h_step) begin
        h_dw <= 0;
        h_val <= h_val >> (32 * RQ % (32 * N));
        h_sub <= h_sub + 2'd1; h_new <= 1'b1;
        if (h_sub == SUB - 1) begin h_v <= 1'b0; h_new <= 1'b0; end
      end
    end
    if (rst) begin h_v <= 1'b0; h_new <= 1'b0; end
  end
  wire emit = h_v && h_new;

  // ================================================================= R0 memories, R1 operand, then npu_requant (8 cycles)
  localparam RL = 9;
  reg [RL:0] rv, tv;
  reg [1:0] rp[0:RL];
  reg [AW-1:0] ra[0:RL];
  reg [N-1:0] rm[0:RL];
  reg [7:0] ti[0:RL];
  integer k;
  always @(posedge clk) begin
    rv <= rst ? {(RL+1){1'b0}} : {rv[RL-1:2], rv[1] && !raw, rv[0], emit};      // raw results leave at 1; the job may end before they reach 9
    tv <= rst ? {(RL+1){1'b0}} : {tv[RL-1:0], tbl_v};
    rp[0] <= h_sub; ra[0] <= h_addr; rm[0] <= h_mask; ti[0] <= tbl_i;
    for (k = 1; k <= RL; k = k + 1) begin rp[k] <= rp[k-1]; ra[k] <= ra[k-1]; rm[k] <= rm[k-1]; ti[k] <= ti[k-1]; end
  end
  wire tw = tv[8];                                // a table entry leaves the requantisers
  wire [31:0] tb0, tb1;
  wire [PEW-1:0] entry = {half, {(PEW-1){1'b0}}} | ((h_grp << LS) + h_sub);
  wire [32*RQ-1:0] x1;
  wire [8*RQ-1:0] qb;
  genvar n;
  generate
    for (n = 0; n < RQ; n = n + 1) begin : g_rq
      reg [31:0] bram[0:(1<<PEW)-1];              // bias        | table of the first operand
      reg [31:0] mram[0:(1<<PEW)-1];              // multiplier  | table of the second operand
      reg [5:0]  sram[0:(1<<PEW)-1];
      reg [31:0] bq, mq, x0, x1r, m1r;
      reg [5:0]  sq, s1r;
      wire [31:0] hv = h_val[n*32+:32], pd = pr_data[(n%Q)*32+:32];
      wire [31:0] raw_o;
      wire mine = pr_we && !pr_table && (pr_part == n / Q);
      wire tl = pr_we && pr_table;
      wire [PEW-1:0] rb = table_op ? hv[7:0] : entry, rm2 = table_op ? hv[15:8] : entry, wad = tw ? ti[8] : pr_entry;
      wire signed [7:0] q_o;
      wire pos = prelu && (x0[31] != x0[30]);
      always @(posedge clk) begin
        if (tw || tl || (mine && pr_sel == 2'd0)) bram[wad] <= tw ? tb0 : tl ? pr_data[31:0] : pd;
        if (tw || (mine && pr_sel == 2'd1)) mram[wad] <= tw ? tb1 : pd;
        if (mine && pr_sel == 2'd2) sram[wad] <= pd[5:0];
        bq <= bram[rb]; mq <= mram[rm2]; sq <= sram[entry];
        x0 <= hv;
        if (tv[0]) begin                          // table pass: unit 0 -> first table, unit 1 -> second table
          x1r <= ({{24{ti[0][7]}}, ti[0]} + (n == 0 ? {{23{r_t1off[8]}}, r_t1off} : {{23{r_t2off[8]}}, r_t2off})) << r_tpre;
          m1r <= (n == 0) ? r_t1mult : r_t2mult;
          s1r <= (n == 0) ? r_t1shift : r_t2shift;
        end else begin
          x1r <= table_op ? (unary ? bq : bq + mq) : is_mac ? x0 + (bias_null ? 32'd0 : bq) : prelu ? {{2{x0[29]}}, x0[29:0]} : x0;
          m1r <= (is_mac && !uni) ? mq : pos ? r_t1mult : r_qmult;                         // PRELU: a scale of its own above 0
          s1r <= (is_mac && !uni) ? sq : pos ? r_t1shift : r_qshift;
        end
      end
      npu_requant i_rq (.clk(clk), .x_i(x1r), .mult_i(m1r), .shift_i(s1r), .out_off_i(r_outoff),
                        .min_i(r_min), .max_i(r_max), .raw_o(raw_o), .q_o(q_o));
      assign x1[n*32+:32] = x1r;
      assign qb[n*8+:8] = q_o;
      if (n == 0) begin : g_t0 assign tb0 = raw_o; end
      if (n == 1) begin : g_t1 assign tb1 = raw_o; end
    end
  endgenerate

  // ================================================================= words for the local buffer
  // INT8: collect RQ bytes at a time
  reg [8*N-1:0] pk;
  wire [8*N-1:0] pk_n;
  generate
    if (SUB == 1) begin : g_pk1 assign pk_n = qb; end
    else begin : g_pkn assign pk_n = {qb, pk[8*N-1:8*RQ]}; end
  endgenerate
  wire q_v = rv[9] && (rp[9] == SUB - 1);
  // raw INT32: N / 4 lanes per word
  reg [32*RQ-1:0] rs;
  reg [2:0] rs_n;
  reg [AW-1:0] rs_a;
  reg [N-1:0] rs_m;
  wire [N-1:0] raw_be;
  genvar b;
  generate for (b = 0; b < N; b = b + 1) begin : g_be assign raw_be[b] = rs_m[b/4]; end endgenerate
  always @(posedge clk) begin
    if (rv[9]) pk <= pk_n;
    if (raw && rv[1]) begin
      rs <= x1; rs_n <= DWELL;
      if (rp[1] == 0) begin rs_a <= ra[1]; rs_m <= rm[1]; end
      else begin rs_a <= rs_a + N; rs_m <= rs_m >> Q; end
    end else if (rs_n != 0) begin
      rs <= rs >> (8 * N % (32 * RQ));
      rs_n <= rs_n - 3'd1;
      if (rs_n != 3'd1) begin rs_a <= rs_a + N; rs_m <= rs_m >> Q; end
    end
    if (rst) rs_n <= 0;
  end

  // ================================================================= result FIFO; npu_seq counts its free places
  localparam FW = AW + 9 * N, LC = $clog2(CR);
  reg [FW-1:0] ff[0:CR-1];
  reg [LC-1:0] fw, fr;
  reg [LC:0] fn;
  wire push = c_v || q_v || (rs_n != 0);
  assign pop = (fn != 0) && (!w_en || w_ack);
  always @(posedge clk) begin
    if (push) begin
      ff[fw] <= c_v ? {c_addr, c_mask, c_data} : q_v ? {ra[9], rm[9], pk_n} : {rs_a, raw_be, rs[8*N-1:0]};
      fw <= fw + 1'b1;
    end
    if (w_ack) w_en <= 1'b0;
    if (pop) begin {w_addr, w_be, w_data} <= ff[fr]; fr <= fr + 1'b1; w_en <= 1'b1; end
    fn <= fn + push - pop;
    if (rst) begin fw <= 0; fr <= 0; fn <= 0; w_en <= 1'b0; end
  end
endmodule
