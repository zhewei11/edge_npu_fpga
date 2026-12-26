// SPDX-License-Identifier: Apache-2.0
// npu_loader: brings a job's weights, biases, multipliers, shifts or function table into the engine while the job before it is
// still being computed. The weight buffer and the parameter memories have two halves that take turns.
//   job flag keep:  the weights and parameters of the job before are used again, nothing is loaded
//   job flag whole: the weights need more than half of the buffer; loading waits until the engine is idle
module npu_loader #(
    parameter N    = 8,
    parameter RQ   = 8,
    parameter WAW  = 10,
    parameter AW   = 20,
    parameter DWK  = 8,
    parameter KHM  = 32,
    parameter PEW  = 8,                           // address width of the parameter memories
    parameter MLAT = 4
) (
    input  wire           clk, rst,
    input  wire           v,                      // a job is waiting; `job` is stable until take
    input  wire [31*32-1:0] job,
    input  wire           x_idle, x_uses, x_whole, // the job being computed
    output wire           ready,
    output reg            half,
    input  wire           take,
    // local buffer
    output reg            p_en,
    output reg  [AW-1:0]  p_addr,
    input  wire           p_ack,
    input  wire [8*N-1:0] p_data,
    // weight buffer: rows (lanes) x byte columns of one word
    output wire           wb_we,
    output wire [N-1:0]   wb_lane, wb_col,
    output wire           wb_spread,              // lane r gets byte r in all columns (depthwise), else all lanes get the word
    output wire           wb_share,               // ... byte 0
    output wire [WAW-1:0] wb_addr,
    // parameter memories
    output wire           pr_we, pr_table,
    output wire [1:0]     pr_sel,                 // 0 bias, 1 multiplier, 2 shift
    output wire [PEW-1:0] pr_entry,
    output wire [3:0]     pr_part                 // which quarter-word of lanes
);
  localparam LN = $clog2(N), Q = N / 4, LQ = $clog2(Q), LR = $clog2(RQ);
  localparam CONV = 3'd0, DW = 3'd1, ADD = 3'd3;
  wire [2:0]  mode = job[32+:3];
  wire        bias_null = job[32+3], raw = job[32+16], ones = job[32+17], share = job[32+18], tabmem = job[32+20], mul = job[32+21], uni = job[32+22];
  wire        keep = job[32+23], whole_f = job[32+24], plain = job[32+25];
  wire [AW-1:0] r_wgt = job[5*32+:AW], r_bias = job[6*32+:AW], r_mult = job[7*32+:AW], r_shift = job[8*32+:AW], r_fbytes = job[18*32+:AW];
  wire [12:0] ic = job[11*32+16+:13];
  wire [9:0]  oc = job[11*32+:10];
  wire [7:0]  kh = job[12*32+24+:8], kw = job[12*32+16+:8];
  wire is_mac = (mode == CONV) || (mode == DW), conv = (mode == CONV), table_op = (mode == ADD) && !mul;
  wire nopar = raw || uni;
  wire need_w = is_mac && !ones && !keep, need_p = is_mac && !(nopar && bias_null) && !keep, need_t = table_op && tabmem && !keep;
  wire fast = (mode == DW) && !share && !plain && (kw <= DWK) && (kh <= KHM);      // see npu_seq
  wire whole = whole_f || table_op;

  localparam L_IDLE = 3'd0, L_W = 3'd1, L_P = 3'd2, L_T = 3'd3, L_WAIT = 3'd4, L_READY = 3'd5;
  reg [2:0] st;
  reg last_half;
  assign ready = (st == L_READY);
  wire free = x_idle || !x_uses || (!whole && !x_whole);
  wire next_half = whole ? 1'b0 : !last_half;

  reg [9:0] cw_last;
  reg [9:0] g_last;
  reg [9:0] cw, lch, g;
  reg [7:0] kx, ky;
  reg [AW-1:0] cur, pix, fb;
  reg [WAW-1:0] wa, gb;
  reg [1:0] pk;
  reg [8:0] ti;
  wire cw_l = (cw == cw_last), kx_l = (kx == kw - 8'd1), ky_l = (ky == kh - 8'd1), k_l = kx_l && ky_l;
  wire [AW-1:0] pitch = share ? 8 : ic;
  wire [AW-1:0] n_pix = pix + pitch, n_fc = fb + r_fbytes, n_fd = fb + N;
  wire adv = !p_en || p_ack;

  // what the word requested is for
  localparam TW = 2, TP = 1, TT = 0;
  reg [2:0] t_k;
  reg [1:0] t_sel;
  reg [LN-1:0] t_lane, t_col;
  reg [WAW-1:0] t_wa;
  reg [9:0] t_ch;
  localparam TGW = 3 + 2 + 2 * LN + WAW + 10;
  reg [TGW-1:0] tag[0:MLAT-1];
  reg [MLAT-1:0] tv;
  integer k;

  always @(posedge clk) begin
    if (p_ack) p_en <= 1'b0;
    case (st)
      L_IDLE: if (v) begin
        cw_last <= ((ic + (N - 1)) >> LN) - 10'd1;
        g_last <= ((oc + (N - 1)) >> LN) - 10'd1;
        {cw, lch, g, kx, ky, ti} <= 0;
        pk <= bias_null ? 2'd1 : 2'd0;
        half <= last_half;
        wa <= {next_half, {(WAW-1){1'b0}}}; gb <= {next_half, {(WAW-1){1'b0}}};
        if (need_w) begin cur <= r_wgt; pix <= r_wgt; fb <= r_wgt; end
        else cur <= need_t ? r_wgt : bias_null ? r_mult : r_bias;
        if (!(need_w || need_p || need_t)) begin
          st <= L_READY;
          if (table_op && !keep) begin half <= 1'b0; last_half <= 1'b0; end
        end else if (free) begin
          half <= next_half; last_half <= next_half;
          st <= need_w ? L_W : need_p ? L_P : L_T;
        end
      end

      L_W: if (adv) begin
        p_en <= 1'b1; p_addr <= cur;
        t_k <= 3'd1 << TW; t_lane <= lch[LN-1:0]; t_col <= fast ? kw - 8'd1 - kx : 0; t_wa <= wa;      // column 0: the newest pixel
        if (conv) begin                           // filter -> pixel -> words of input channels
          cw <= cw_l ? 10'd0 : cw + 10'd1;
          cur <= cur + N;
          wa <= wa + 1'b1;
          if (cw_l) begin
            pix <= n_pix; cur <= n_pix;
            kx <= kx_l ? 8'd0 : kx + 8'd1;
            if (kx_l) ky <= ky_l ? 8'd0 : ky + 8'd1;
            if (k_l) begin
              lch <= lch + 10'd1;
              fb <= n_fc; pix <= n_fc; cur <= n_fc;
              if (&lch[LN-1:0]) gb <= wa + 1'b1; else wa <= gb;
            end
          end
        end else begin                            // group of channels -> pixel
          pix <= n_pix; cur <= n_pix;
          if (!fast || kx_l) wa <= wa + 1'b1;
          kx <= kx_l ? 8'd0 : kx + 8'd1;
          if (kx_l) ky <= ky_l ? 8'd0 : ky + 8'd1;
          if (k_l) begin g <= g + 10'd1; fb <= n_fd; pix <= n_fd; cur <= n_fd; end
        end
        if (conv ? (cw_l && k_l && lch == oc - 10'd1) : (k_l && (g == g_last || share))) begin
          st <= need_p ? L_P : L_WAIT;
          lch <= 0;
          cur <= bias_null ? r_mult : r_bias;
        end
      end

      L_P: if (adv) begin                         // N / 4 channels per word
        p_en <= 1'b1; p_addr <= cur; t_k <= 3'd1 << TP; t_sel <= pk; t_ch <= lch;
        cur <= cur + N;
        lch <= lch + Q;
        if (lch + Q >= oc) begin
          lch <= 0; pk <= pk + 2'd1;
          cur <= (pk == 2'd0) ? r_mult : r_shift;
          if (nopar || pk == 2'd2) st <= L_WAIT;
        end
      end

      L_T: if (adv) begin                         // 256 INT32 entries
        p_en <= 1'b1; p_addr <= cur; t_k <= 3'd1 << TT; t_ch <= {2'b0, ti[7:0]};
        cur <= cur + 4;
        ti <= ti + 9'd1;
        if (ti == 9'd255) st <= L_WAIT;
      end

      L_WAIT: if (!p_en && tv == 0) st <= L_READY;
      L_READY: if (take) st <= L_IDLE;
      default: st <= L_IDLE;
    endcase
    tag[0] <= {t_k, t_sel, t_lane, t_col, t_wa, t_ch};
    for (k = 1; k < MLAT; k = k + 1) tag[k] <= tag[k-1];
    tv <= {tv[MLAT-2:0], p_ack};
    if (rst) begin st <= L_IDLE; p_en <= 1'b0; tv <= 0; last_half <= 1'b0; end
  end

  wire [2:0] a_k; wire [LN-1:0] a_lane, a_col; wire [9:0] a_ch;
  assign {a_k, pr_sel, a_lane, a_col, wb_addr, a_ch} = tag[MLAT-1];
  wire a_v = tv[MLAT-1];
  assign wb_we = a_v && a_k[TW];
  assign wb_spread = !conv;
  assign wb_share = share;
  assign wb_lane = conv ? {{(N-1){1'b0}}, 1'b1} << a_lane : {N{1'b1}};
  assign wb_col = conv ? {N{1'b1}} : {{(N-1){1'b0}}, 1'b1} << a_col;
  assign pr_we = a_v && (a_k[TP] || a_k[TT]);
  assign pr_table = a_k[TT];
  wire [9:0] a_entry = a_ch >> LR;
  assign pr_entry = a_k[TT] ? a_ch[7:0] : {half, a_entry[PEW-2:0]};
  assign pr_part = (a_ch >> LQ) & (RQ / Q - 1);
endmodule

// npu_wbuf: weight buffer, N lanes of N bytes x 2^WAW; read data 2 cycles after the address.
module npu_wbuf #(parameter N = 8, parameter WAW = 10) (
    input  wire           clk,
    input  wire           we,
    input  wire [N-1:0]   lane, col,
    input  wire           spread, share,
    input  wire [WAW-1:0] waddr,
    input  wire [8*N-1:0] wdata,
    input  wire [WAW-1:0] raddr,
    output wire [8*N*N-1:0] q
);
  genvar n;
  generate
    for (n = 0; n < N; n = n + 1) begin : g_lane
      reg [8*N-1:0] mem[0:(1<<WAW)-1];
      reg [8*N-1:0] q0, q1;
      wire [8*N-1:0] d = !spread ? wdata : {N{share ? wdata[7:0] : wdata[n*8+:8]}};
      integer c;
      always @(posedge clk) begin
        for (c = 0; c < N; c = c + 1) if (we && lane[n] && col[c]) mem[waddr][c*8+:8] <= d[c*8+:8];
        q0 <= mem[raddr];
        q1 <= q0;
      end
      assign q[n*8*N+:8*N] = q1;
    end
  endgenerate
endmodule
