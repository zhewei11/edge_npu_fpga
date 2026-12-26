// SPDX-License-Identifier: Apache-2.0
// npu_core: small INT8 accelerator for TFLite (Micro) operators, 64 MAC / cycle.
//
//   CONV      any kernel/stride, per-channel requantisation     64 MAC/cycle (8 in-ch x 8 out-ch)
//   DWCONV    depth multiplier 1                                  8 MAC/cycle
//   MAXPOOL   same loop as DWCONV, max instead of sum
//   ADD       two INT8 tensors; +mul: element-wise product;       2 elements/cycle
//             +unary: one tensor through a 256-entry table (QUANTIZE, or any function of one INT8 value)
//   COPY      strided 2-D copy / fill (channel PAD)               8 bytes / 2 cycles
//
// FULLY_CONNECTED / matrix products are CONV with a 1x1 kernel (up to 4096 inputs). Modifiers for CONV/DWCONV:
//   raw       write the INT32 accumulators instead of requantised INT8 (dynamic quantisation, LLMs, sums)
//   ones      DWCONV with all weights = 1 (window sums for AVERAGE_POOL / MEAN)
//   uni       one multiplier/shift for all channels (QMULT/QSHIFT) instead of per-channel arrays
//   share     DWCONV with one weight column for all channels (attention-weighted sum of a value cache)
//
// Tensors stay in TFLite layout (NHWC data, OHWI / 1HWC weights): no compiler, no reformatting.
// Results are bit-exact with the TFLite Micro reference kernels (see npu_soc/sim/tb_npu.cpp).
// One 64-bit memory port (npu_tcm port B, any byte alignment); writes have priority over reads.
module npu_core #(
    parameter AW   = 20,    // memory byte address width
    parameter WAW  = 9,     // weight buffer: 8 lanes x 64 bit x 2^WAW
    parameter MLAT = 4      // memory read latency (npu_tcm B_LAT)
) (
    input  wire          clk,
    input  wire          rst,
    // register port (32-bit words)
    input  wire          reg_we,
    input  wire [4:0]    reg_addr,
    input  wire [31:0]   reg_wdata,
    output reg  [31:0]   reg_rdata,
    output wire          busy_o,
    output reg           irq_o,          // pulse when an operation completes
    // memory port
    output wire          mem_en,
    output wire          mem_we,
    output wire [7:0]    mem_be,
    output wire [AW-1:0] mem_addr,
    output wire [63:0]   mem_wdata,
    input  wire [63:0]   mem_rdata
);
  localparam CONV = 3'd0, DW = 3'd1, POOL = 3'd2, ADD = 3'd3, COPY = 3'd4;

  // ================================================================= registers
  reg [2:0] mode;
  reg bias_null, fill, raw, ones, share, unary, tabmem, mul, uni;
  reg [AW-1:0] r_in, r_in2, r_out, r_wgt, r_bias, r_mult, r_shift;
  reg [AW-1:0] r_row, r_rowstep, r_colstep, r_outpix, r_fbytes, r_len;
  reg [11:0] r_ih, r_iw, r_oh, r_ow;
  reg [12:0] r_ic;                             // input channels (1..4096)
  reg [9:0]  r_oc;                             // output channels of this run (1..512)
  reg [7:0]  r_kh, r_kw, r_pt, r_pl, r_sh, r_sw;
  reg signed [8:0] r_inoff, r_outoff;
  reg signed [7:0] r_min, r_max;
  reg [31:0] r_qmult, r_t1mult, r_t2mult;
  reg signed [5:0] r_qshift, r_t1shift, r_t2shift;
  reg signed [8:0] r_t1off, r_t2off;
  reg [4:0] r_tpre;
  reg [7:0] r_fillv;
  reg [31:0] r_cycles;
  reg start;

  always @(posedge clk) begin
    start <= 1'b0;
    if (reg_we) case (reg_addr)
      5'd0:  start <= reg_wdata[0];
      5'd1:  {uni, mul, tabmem, unary, share, ones, raw, r_fillv, fill, bias_null, mode} <= {reg_wdata[22:8], reg_wdata[4:0]};
      5'd2:  r_in <= reg_wdata[AW-1:0];
      5'd3:  r_in2 <= reg_wdata[AW-1:0];
      5'd4:  r_out <= reg_wdata[AW-1:0];
      5'd5:  r_wgt <= reg_wdata[AW-1:0];
      5'd6:  r_bias <= reg_wdata[AW-1:0];
      5'd7:  r_mult <= reg_wdata[AW-1:0];
      5'd8:  r_shift <= reg_wdata[AW-1:0];
      5'd9:  {r_ih, r_iw} <= {reg_wdata[27:16], reg_wdata[11:0]};
      5'd10: {r_oh, r_ow} <= {reg_wdata[27:16], reg_wdata[11:0]};
      5'd11: {r_ic, r_oc} <= {reg_wdata[28:16], reg_wdata[9:0]};
      5'd12: {r_kh, r_kw, r_sh, r_sw} <= reg_wdata;
      5'd13: {r_pt, r_pl} <= reg_wdata[15:0];
      5'd14: r_row <= reg_wdata[AW-1:0];
      5'd15: r_rowstep <= reg_wdata[AW-1:0];
      5'd16: r_colstep <= reg_wdata[AW-1:0];
      5'd17: r_outpix <= reg_wdata[AW-1:0];
      5'd18: r_fbytes <= reg_wdata[AW-1:0];
      5'd19: r_len <= reg_wdata[AW-1:0];
      5'd20: {r_outoff, r_inoff} <= {reg_wdata[24:16], reg_wdata[8:0]};
      5'd21: {r_max, r_min} <= reg_wdata[15:0];
      5'd22: r_qmult <= reg_wdata;
      5'd23: r_qshift <= reg_wdata[5:0];
      5'd24: r_t1mult <= reg_wdata;
      5'd25: r_t2mult <= reg_wdata;
      5'd26: {r_tpre, r_t1shift, r_t1off} <= {reg_wdata[28:24], reg_wdata[21:16], reg_wdata[8:0]};
      5'd27: {r_t2shift, r_t2off} <= {reg_wdata[21:16], reg_wdata[8:0]};
      default: ;
    endcase
    reg_rdata <= (reg_addr == 5'd0) ? {31'b0, busy_o} : (reg_addr == 5'd28) ? r_cycles : 32'h4e505531;  // "NPU1"
  end

  wire is_mac = (mode == CONV) || (mode == DW);
  wire lanewise = (mode == DW) || (mode == POOL);
  wire nopar = raw || uni;                        // no per-channel multipliers to load

  // ================================================================= sequencer
  localparam IDLE = 3'd0, LOADW = 3'd1, LOADP = 3'd2, TABLE = 3'd3, RUN = 3'd4, DRAIN = 3'd5, GAP = 3'd6;
  reg [2:0] st;
  assign busy_o = (st != IDLE) || start;

  wire [9:0] cw_n = (r_ic + 13'd7) >> 3;       // input words per pixel (CONV)
  wire [6:0] og_n = (r_oc + 10'd7) >> 3;       // output channel groups
  wire [9:0] cw_last_v = lanewise ? 10'd0 : cw_n - 10'd1;

  // read request (issued this cycle) + tag; writes win the port
  reg           wr_v;
  reg  [AW-1:0] wr_a;
  reg  [63:0]   wr_d;
  reg  [7:0]    wr_be;
  wire          go = !wr_v;                     // port free for the sequencer
  reg           rd_v, fl_v;
  reg  [AW-1:0] rd_a;

  // tag kinds
  localparam TK_MAC = 3'd0, TK_W = 3'd1, TK_P = 3'd2, TK_A = 3'd3, TK_B = 3'd4, TK_C = 3'd5, TK_T = 3'd6;
  localparam TGW = 3 + 8 + 1 + 1 + 1 + AW + 8 + 10 + WAW;
  reg [2:0] tk; reg [7:0] t_mask, t_omask; reg t_first, t_last, t_inr; reg [AW-1:0] t_oa; reg [9:0] t_ch; reg [WAW-1:0] t_wa;

  // ---------------- counters
  reg [11:0] ox, oy;
  reg signed [12:0] ix, iy, ix0, iy0;
  reg [7:0] kx, ky;
  reg [9:0] cw;
  reg [6:0] g;
  reg [AW-1:0] p_oy, p_ox, p_g, p_ky, p_kx, a_cur, o_pix, o_g;
  reg [WAW-1:0] wa;
  reg [9:0] lch;
  reg [1:0] pk;
  reg [8:0] tcnt;
  reg [2:0] dcnt;
  reg opb;
  reg [AW-1:0] left;
  reg [2:0] inflight;
  wire cr_inc, cr_dec;

  wire cw_l = (cw == cw_last_v);
  wire kx_l = (kx == r_kw - 8'd1);
  wire ky_l = (ky == r_kh - 8'd1);
  wire g_l  = (g == og_n - 7'd1);
  wire ox_l = (ox == r_ow - 12'd1);
  wire oy_l = (oy == r_oh - 12'd1);
  wire first = (cw == 0) && (kx == 0) && (ky == 0);
  wire last  = cw_l && kx_l && ky_l;
  wire inr = (iy >= 0) && (iy < $signed({1'b0, r_ih})) && (ix >= 0) && (ix < $signed({1'b0, r_iw}));
  wire credit = (inflight < 3'd4);
  wire [7:0] tail_ic = (r_ic[2:0] == 0) ? 8'hff : ~(8'hff << r_ic[2:0]);
  wire [7:0] tail_oc = (r_oc[2:0] == 0) ? 8'hff : ~(8'hff << r_oc[2:0]);
  wire [7:0] tail_ln = (left >= 8) ? 8'hff : ~(8'hff << left[2:0]);

  wire run_mac = (st == RUN) && (mode != ADD) && (mode != COPY) && go && (credit || !first);
  wire run_add = (st == RUN) && (mode == ADD) && go && ((opb && !unary) || credit);
  wire run_cp  = (st == RUN) && (mode == COPY) && opb;   // every other cycle: reads and writes interleave
  assign cr_inc = (run_mac && first) || (run_add && (unary || !opb));

  wire [AW-1:0] d_grp = lanewise ? {{(AW-4){1'b0}}, 4'd8} : {AW{1'b0}};
  wire [AW-1:0] n_kx = p_kx + {{(AW-13){1'b0}}, r_ic};
  wire [AW-1:0] n_lw = share ? p_kx + 8 : n_kx;   // next weight pixel
  wire [AW-1:0] n_ky = p_ky + r_row;
  wire [AW-1:0] n_g  = p_g + d_grp;
  wire [AW-1:0] n_ox = p_ox + r_colstep;
  wire [AW-1:0] n_oy = p_oy + r_rowstep;

  // weight loader: CONV walks filter o -> pixel -> channel word; DW walks group -> pixel
  wire lw_step_cw = cw_l, lw_step_kx = cw_l && kx_l, lw_step_f = cw_l && kx_l && ky_l;
  wire lw_done = lw_step_f && ((mode == CONV) ? (lch == r_oc - 10'd1) : (g_l || share));
  wire [9:0] lch_n = lch + 10'd1;

  always @(posedge clk) begin
    rd_v <= 1'b0;
    fl_v <= 1'b0;
    irq_o <= 1'b0;
    if (st != IDLE) r_cycles <= r_cycles + 32'd1;
    case (st)
      IDLE: if (start) begin
        r_cycles <= 0;
        {ox, oy, kx, ky, cw, g, lch, pk, tcnt, dcnt, opb, wa} <= 0;
        p_oy <= r_in; p_ox <= r_in; p_g <= r_in; p_ky <= r_in; p_kx <= r_in; a_cur <= r_in;
        o_pix <= r_out; o_g <= r_out;
        ix0 <= -$signed({5'b0, r_pl}); iy0 <= -$signed({5'b0, r_pt});
        ix <= -$signed({5'b0, r_pl}); iy <= -$signed({5'b0, r_pt});
        left <= r_len;
        if (is_mac && !ones) begin
          st <= LOADW; p_g <= r_wgt; p_kx <= r_wgt; a_cur <= r_wgt; p_ky <= 0;
        end else if (is_mac && !(nopar && bias_null)) begin
          st <= LOADP; pk <= bias_null ? 2'd1 : 2'd0; a_cur <= bias_null ? r_mult : r_bias;
        end else if (mode == ADD && !mul) begin
          st <= TABLE; a_cur <= r_wgt;
        end else st <= RUN;
      end

      LOADW: begin  // memory port has no writers here
        rd_v <= 1'b1; rd_a <= a_cur; tk <= TK_W;
        t_mask <= (mode == CONV) ? (8'd1 << lch[2:0]) : 8'd1;
        t_wa <= wa;
        cw <= cw_l ? 10'd0 : cw + 10'd1;
        a_cur <= a_cur + 8;
        wa <= wa + 1'b1;
        if (cw_l) begin kx <= kx_l ? 8'd0 : kx + 8'd1; p_kx <= n_lw; a_cur <= n_lw; end
        if (lw_step_kx) ky <= ky_l ? 8'd0 : ky + 8'd1;
        if (lw_step_f) begin
          if (mode == CONV) begin
            lch <= lch_n;
            p_g <= p_g + r_fbytes; p_kx <= p_g + r_fbytes; a_cur <= p_g + r_fbytes;
            if (lch[2:0] == 3'd7) p_ky[WAW-1:0] <= wa + 1'b1;     // p_ky doubles as "group base"
            wa <= (lch[2:0] == 3'd7) ? wa + 1'b1 : p_ky[WAW-1:0];
          end else begin
            g <= g + 7'd1;
            p_g <= p_g + 8; p_kx <= p_g + 8; a_cur <= p_g + 8;
          end
        end
        if (lw_done) begin
          st <= (nopar && bias_null) ? GAP : LOADP; lch <= 0; g <= 0; pk <= bias_null ? 2'd1 : 2'd0;
          a_cur <= bias_null ? r_mult : r_bias;
        end
      end

      LOADP: begin
        rd_v <= 1'b1; rd_a <= a_cur; tk <= TK_P; t_mask <= {6'b0, pk}; t_ch <= lch;
        a_cur <= a_cur + 4;
        lch <= lch_n;
        if (lch == r_oc - 10'd1) begin
          lch <= 0; pk <= pk + 2'd1;
          a_cur <= (pk == 2'd0) ? r_mult : r_shift;
          if (nopar || pk == 2'd2) st <= GAP;
        end
      end

      GAP: begin    // the last weights / parameters are still in flight
        wa <= 0; p_ky <= r_in; p_kx <= r_in; p_g <= r_in; a_cur <= r_in;
        dcnt <= dcnt + 3'd1;
        if (dcnt == 3'd5) begin dcnt <= 0; st <= RUN; end
      end

      TABLE: begin  // tabmem: load 256 INT32 entries (index = input byte), else compute both tables
        rd_v <= tabmem && !tcnt[8]; rd_a <= a_cur; tk <= TK_T; t_ch <= {2'b0, tcnt[7:0]};
        a_cur <= a_cur + 4;
        tcnt <= tcnt + 9'd1;
        if (tcnt == 9'd280) begin st <= RUN; a_cur <= r_in; end   // 256 entries + pipeline latency
      end

      RUN: begin
        if (run_mac) begin
          rd_v <= 1'b1; rd_a <= a_cur; tk <= TK_MAC;
          t_mask <= (mode == CONV && cw_l) ? tail_ic : 8'hff;
          t_inr <= inr; t_first <= first; t_last <= last; t_wa <= wa;
          t_oa <= o_g; t_ch <= {g, 3'b0}; t_omask <= g_l ? tail_oc : 8'hff;
          wa <= wa + 1'b1;
          cw <= cw_l ? 10'd0 : cw + 10'd1;
          a_cur <= a_cur + 8;
          if (cw_l) begin
            if (!kx_l) begin
              kx <= kx + 8'd1; ix <= ix + 13'sd1; p_kx <= n_kx; a_cur <= n_kx;
            end else begin
              kx <= 0; ix <= ix0;
              if (!ky_l) begin
                ky <= ky + 8'd1; iy <= iy + 13'sd1; p_ky <= n_ky; p_kx <= n_ky; a_cur <= n_ky;
              end else begin
                ky <= 0; iy <= iy0;
                if (!g_l) begin
                  g <= g + 7'd1; o_g <= o_g + (raw ? 32 : 8);
                  if (share) wa <= 0;
                  p_g <= n_g; p_ky <= n_g; p_kx <= n_g; a_cur <= n_g;
                end else begin
                  g <= 0; wa <= 0;
                  if (!ox_l) begin
                    ox <= ox + 12'd1; ix0 <= ix0 + $signed({5'b0, r_sw}); ix <= ix0 + $signed({5'b0, r_sw});
                    p_ox <= n_ox; p_g <= n_ox; p_ky <= n_ox; p_kx <= n_ox; a_cur <= n_ox;
                  end else begin
                    ox <= 0; ix0 <= -$signed({5'b0, r_pl}); ix <= -$signed({5'b0, r_pl});
                    oy <= oy + 12'd1; iy0 <= iy0 + $signed({5'b0, r_sh}); iy <= iy0 + $signed({5'b0, r_sh});
                    p_oy <= n_oy; p_ox <= n_oy; p_g <= n_oy; p_ky <= n_oy; p_kx <= n_oy; a_cur <= n_oy;
                    if (oy_l) st <= DRAIN;
                  end
                  o_pix <= o_pix + r_outpix; o_g <= o_pix + r_outpix;
                end
              end
            end
          end
        end
        if (run_add) begin
          rd_v <= 1'b1; rd_a <= (opb && !unary) ? r_in2 + (a_cur - r_in) : a_cur; tk <= (opb || unary) ? TK_B : TK_A;
          t_oa <= o_g; t_omask <= tail_ln; t_last <= 1'b1; t_ch <= 0;
          opb <= !opb && !unary;
          if (opb || unary) begin
            a_cur <= a_cur + 8; o_g <= o_g + 8; left <= left - 8;
            if (left <= 8) st <= DRAIN;
          end
        end
        if (mode == COPY) opb <= !opb;
        if (run_cp) begin
          rd_v <= !fill; fl_v <= fill; rd_a <= a_cur; tk <= TK_C;
          t_oa <= o_g; t_omask <= tail_ln;
          a_cur <= a_cur + 8; o_g <= o_g + 8; left <= left - 8;
          if (left <= 8) begin
            left <= r_len;
            p_ox <= n_ox; a_cur <= n_ox;
            o_pix <= o_pix + r_outpix; o_g <= o_pix + r_outpix;
            ox <= ox + 12'd1;
            if (ox_l) begin ox <= 0; oy <= oy + 12'd1; if (oy_l) st <= DRAIN; end
          end
        end
      end

      DRAIN: begin
        dcnt <= (inflight != 0 || pipe_busy || wr_v || rd_v || fl_v) ? 3'd0 : dcnt + 3'd1;
        if (dcnt == 3'd5) begin st <= IDLE; irq_o <= 1'b1; end
      end
      default: st <= IDLE;
    endcase
    if (rst) begin st <= IDLE; r_cycles <= 0; end
  end

  // ================================================================= memory port
  // rd_v/fl_v are registered, so a write that shows up in the same cycle is queued for one cycle.
  // Reads were only issued when wr_v was low; wr_v can rise at the same edge as rd_v, therefore
  // the write waits in wr_* until the read slot has passed (wr_v blocks new reads via 'go').
  wire rd_now = rd_v;
  wire wr_now = wr_v && !rd_v;
  assign mem_en    = rd_now || wr_now;
  assign mem_we    = wr_now;
  assign mem_addr  = rd_now ? rd_a : wr_a;
  assign mem_be    = wr_be;
  assign mem_wdata = wr_d;

  // ================================================================= tag pipeline
  wire [TGW-1:0] tag_in = {tk, t_mask, t_first, t_last, t_inr, t_oa, t_omask, t_ch, t_wa};
  reg [TGW-1:0] tag[0:MLAT-1];
  reg [MLAT-1:0] tv;
  integer k;
  always @(posedge clk) begin
    tag[0] <= tag_in;
    for (k = 1; k < MLAT; k = k + 1) tag[k] <= tag[k-1];
    tv <= rst ? {MLAT{1'b0}} : {tv[MLAT-2:0], rd_v};
  end
  wire [2:0] a_k; wire [7:0] a_mask, a_omask; wire a_first, a_last, a_inr; wire [AW-1:0] a_oa; wire [9:0] a_ch; wire [WAW-1:0] a_wa;
  assign {a_k, a_mask, a_first, a_last, a_inr, a_oa, a_omask, a_ch, a_wa} = tag[MLAT-1];
  wire a_v = tv[MLAT-1];
  wire a_mac = a_v && (a_k == TK_MAC);

  // ================================================================= weight buffer (8 x 64 x 2^WAW)
  wire [WAW-1:0] wra = tag[MLAT-3][WAW-1:0];     // read 2 cycles ahead: RAM register + output register
  wire [511:0] w_q;
  genvar n;
  generate
    for (n = 0; n < 8; n = n + 1) begin : g_wb
      reg [63:0] ram[0:(1<<WAW)-1];
      reg [63:0] q0, q1;
      always @(posedge clk) begin
        if (a_v && a_k == TK_W && a_mask[n]) ram[a_wa] <= mem_rdata;
        q0 <= ram[wra];
        q1 <= q0;
      end
      assign w_q[n*64+:64] = q1;
    end
  endgenerate

  // ================================================================= 8 x 8 MAC array
  reg signed [8:0]  x1[0:7];
  reg signed [7:0]  w1[0:63];
  reg signed [16:0] p2[0:63];
  reg signed [18:0] h3[0:15];
  reg signed [19:0] s4[0:7];
  reg signed [31:0] acc[0:7];
  reg [4:1] mv, mfirst, mlast;
  reg [AW-1:0] moa[1:5]; reg [7:0] mom[1:5]; reg [9:0] mch[1:5];
  reg push5;
  integer r, c;
  always @(posedge clk) begin
    for (c = 0; c < 8; c = c + 1)
      x1[c] <= !(a_inr && a_mask[c]) ? ((mode == POOL) ? -9'sd128 : 9'sd0)
                                     : $signed({mem_rdata[c*8+7], mem_rdata[c*8+:8]}) + r_inoff;
    for (r = 0; r < 8; r = r + 1) begin
      for (c = 0; c < 8; c = c + 1) begin
        w1[r*8+c] <= (mode == POOL || ones) ? 8'sd1 : $signed(w_q[(r*64+c*8)+:8]);
        p2[r*8+c] <= x1[c] * w1[r*8+c];
      end
      // lanewise operators use only row 0: lane r takes product (0, r)
      h3[r*2]   <= lanewise ? $signed({{2{p2[r][16]}}, p2[r]}) : p2[r*8] + p2[r*8+1] + p2[r*8+2] + p2[r*8+3];
      h3[r*2+1] <= lanewise ? 19'sd0 : p2[r*8+4] + p2[r*8+5] + p2[r*8+6] + p2[r*8+7];
      s4[r] <= h3[r*2] + h3[r*2+1];
      if (mv[4]) begin
        if (mfirst[4]) acc[r] <= s4[r];
        else if (mode == POOL) acc[r] <= (s4[r] > acc[r]) ? {{12{s4[r][19]}}, s4[r]} : acc[r];
        else acc[r] <= acc[r] + s4[r];
      end
    end
    mv <= rst ? 4'b0 : {mv[3:1], a_mac};
    mfirst <= {mfirst[3:1], a_first};
    mlast <= {mlast[3:1], a_last};
    push5 <= !rst && mv[4] && mlast[4];
    moa[1] <= a_oa; mom[1] <= a_omask; mch[1] <= a_ch;
    for (r = 2; r <= 5; r = r + 1) begin moa[r] <= moa[r-1]; mom[r] <= mom[r-1]; mch[r] <= mch[r-1]; end
  end

  // ================================================================= group FIFO (4 deep, credits)
  localparam FW = 256 + AW + 8 + 10;
  reg [FW-1:0] fifo[0:3];
  reg [1:0] fw, fr;
  reg [2:0] fcnt;
  reg [63:0] opa_q;
  wire push_add = a_v && (a_k == TK_B);
  wire push = push5 || push_add;
  wire [255:0] acc_flat;
  generate for (n = 0; n < 8; n = n + 1) begin : g_af assign acc_flat[n*32+:32] = acc[n]; end endgenerate
  wire [FW-1:0] fin = push_add ? {128'b0, mem_rdata, unary ? mem_rdata : opa_q, a_oa, a_omask, a_ch} : {acc_flat, moa[5], mom[5], mch[5]};
  reg [1:0] pr;                                   // lane pair being requantised
  reg  ph;                                        // raw output: one lane pair every 2 cycles (one 64-bit write each)
  wire fv = (fcnt != 0);
  wire emit = fv && !(raw && ph);
  wire pop = fv && (pr == 2'd3) && (!raw || ph);
  assign cr_dec = pop;
  always @(posedge clk) begin
    if (a_v && a_k == TK_A) opa_q <= mem_rdata;
    if (push) begin fifo[fw] <= fin; fw <= fw + 2'd1; end
    ph <= fv && raw && !ph;
    if (fv && (!raw || ph)) pr <= pr + 2'd1;
    if (pop) fr <= fr + 2'd1;
    fcnt <= fcnt + {2'b0, push} - {2'b0, pop};
    inflight <= inflight + {2'b0, cr_inc} - {2'b0, cr_dec};
    if (rst || st == IDLE) begin fw <= 0; fr <= 0; fcnt <= 0; pr <= 0; ph <= 0; inflight <= 0; end
  end
  wire [255:0] f_acc; wire [AW-1:0] f_oa; wire [7:0] f_om; wire [9:0] f_ch;
  assign {f_acc, f_oa, f_om, f_ch} = fifo[fr];

  // ================================================================= requantisation, 2 lanes / cycle
  // R0 lane select + parameter/table RAM read, R1 bias or table sum, then npu_requant (8 cycles)
  localparam RL = 11;                             // R0 .. byte available
  reg [RL:0] rv;
  reg [1:0]  rp[0:RL];
  reg [AW-1:0] ra[0:RL]; reg [7:0] rm[0:RL];
  wire [7:0] raw_i;                               // table index
  reg  [7:0] tix[0:RL];
  reg  [RL:0] tvv;
  wire tbl = (st == TABLE) && !tcnt[8] && !tabmem;
  assign raw_i = tcnt[7:0];
  always @(posedge clk) begin
    rv <= rst ? {(RL+1){1'b0}} : {rv[RL-1:0], emit};
    tvv <= rst ? {(RL+1){1'b0}} : {tvv[RL-1:0], tbl};
    rp[0] <= pr; ra[0] <= f_oa; rm[0] <= f_om; tix[0] <= raw_i;
    for (k = 1; k <= RL; k = k + 1) begin rp[k] <= rp[k-1]; ra[k] <= ra[k-1]; rm[k] <= rm[k-1]; tix[k] <= tix[k-1]; end
  end
  wire signed [31:0] rq_raw[0:1];
  wire [7:0] rq_b[0:1];
  wire [31:0] rq_x[0:1];                          // value before requantisation (valid with rv[1])
  generate
    for (n = 0; n < 2; n = n + 1) begin : g_rq
      wire [2:0] lane = {pr, n[0]};
      reg [31:0] bram[0:255];                     // bias   (CONV/DW)  | table 1 (ADD)
      reg [31:0] mram[0:255];                     // mult   (CONV/DW)  | table 2 (ADD)
      reg [5:0]  sram[0:255];
      reg [31:0] bq, mq, x0, x1r, m1r;
      reg [5:0]  sq, s1r;
      reg signed [8:0] ea, eb;                    // element-wise product operands
      wire signed [31:0] ep = ea * eb;
      wire tl = a_v && (a_k == TK_T);
      assign rq_x[n] = x1r;
      wire pw = a_v && (a_k == TK_P) && (a_ch[0] == n[0]);
      wire tw = tvv[8];                           // raw_o of the table pass
      wire [7:0] paddr = {f_ch[8:3], pr};
      wire [7:0] rb = (mode == ADD) ? f_acc[{1'b0, lane}*8+:8] : paddr;
      wire [7:0] rmu = (mode == ADD) ? f_acc[({1'b0, lane}+4'd8)*8+:8] : paddr;
      wire [7:0] wad = tw ? tix[8] : tl ? a_ch[7:0] : a_ch[8:1];
      always @(posedge clk) begin
        if (tw || tl || (pw && a_mask[1:0] == 2'd0)) bram[wad] <= tw ? rq_raw[0] : mem_rdata[31:0];
        if (tw || (pw && a_mask[1:0] == 2'd1)) mram[wad] <= tw ? rq_raw[1] : mem_rdata[31:0];
        if (pw && a_mask[1:0] == 2'd2) sram[wad] <= mem_rdata[5:0];
        bq <= bram[rb]; mq <= mram[rmu]; sq <= sram[paddr];
        x0 <= f_acc[lane*32+:32];
        ea <= $signed(rb) + r_t1off;
        eb <= $signed(rmu) + r_t2off;
        if (tvv[0]) begin                         // table pass: unit 0 -> table 1, unit 1 -> table 2
          x1r <= ({{24{tix[0][7]}}, tix[0]} + (n == 0 ? {{23{r_t1off[8]}}, r_t1off} : {{23{r_t2off[8]}}, r_t2off})) << r_tpre;
          m1r <= (n == 0) ? r_t1mult : r_t2mult;
          s1r <= (n == 0) ? r_t1shift : r_t2shift;
        end else begin
          x1r <= (mode == ADD) ? (mul ? ep : unary ? bq : bq + mq) : is_mac ? x0 + (bias_null ? 32'd0 : bq) : x0;
          m1r <= (is_mac && !uni) ? mq : r_qmult;
          s1r <= (is_mac && !uni) ? sq : r_qshift;
        end
      end
      npu_requant i_rq (.clk(clk), .x_i(x1r), .mult_i(m1r), .shift_i(s1r), .out_off_i(r_outoff),
                        .min_i(r_min), .max_i(r_max), .raw_o(rq_raw[n]), .q_o(rq_b[n]));
    end
  endgenerate

  // ================================================================= write back
  reg [47:0] pk6;
  wire rq_v = rv[9];                              // q_o valid
  wire rq_wr = rq_v && (rp[9] == 2'd3) && !raw;
  wire cp_wr = a_v && (a_k == TK_C);
  wire pipe_busy = (|tv) || (|mv) || push5 || (|rv);
  always @(posedge clk) begin
    if (rq_v) case (rp[9])
      2'd0: pk6[15:0] <= {rq_b[1], rq_b[0]};
      2'd1: pk6[31:16] <= {rq_b[1], rq_b[0]};
      2'd2: pk6[47:32] <= {rq_b[1], rq_b[0]};
      default: ;
    endcase
    if (wr_now) wr_v <= 1'b0;
    if (rq_wr) begin wr_v <= 1'b1; wr_a <= ra[9]; wr_be <= rm[9]; wr_d <= {rq_b[1], rq_b[0], pk6}; end
    if (raw && rv[1]) begin
      wr_v <= 1'b1; wr_a <= ra[1] + {rp[1], 3'b0}; wr_d <= {rq_x[1], rq_x[0]};
      wr_be <= {{4{rm[1][{rp[1], 1'b1}]}}, {4{rm[1][{rp[1], 1'b0}]}}};
    end
    if (cp_wr) begin wr_v <= 1'b1; wr_a <= a_oa; wr_be <= a_omask; wr_d <= mem_rdata; end
    if (fl_v)  begin wr_v <= 1'b1; wr_a <= t_oa; wr_be <= t_omask; wr_d <= {8{r_fillv}}; end
    if (rst) wr_v <= 1'b0;
  end

`ifdef NPU_TRACE
  always @(posedge clk) begin
    if (start) $display("npu start mode %0d in %05x out %05x wgt %05x ih/iw %0d/%0d oh/ow %0d/%0d ic %0d oc %0d k %0dx%0d len %0d",
                        mode, r_in, r_out, r_wgt, r_ih, r_iw, r_oh, r_ow, r_ic, r_oc, r_kh, r_kw, r_len);
    if (irq_o) $display("npu done %0d cycles", r_cycles);
  end
`endif
endmodule
