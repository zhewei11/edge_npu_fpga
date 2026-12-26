// SPDX-License-Identifier: Apache-2.0
// npu_seq: walks through a job and issues one operand read of N bytes per cycle, with a tag that says what to do with the data.
//
// Convolution order: row, column, group of N output channels, kernel row, kernel column, word of N input channels.
// Depthwise ("fast": kernel at most DWK wide, KHM high): row, group, column, new kernel column, kernel row. The PE array keeps the
// last DWK - 1 pixels of every kernel row, so each pixel is read once per output row and a whole kernel row is done per cycle.
// With column dilation d it keeps them for each of the d interleaved sets of columns: needs stride 1 and kernel height x min(d, columns) <= KHM;
// the driver sets job flag 25 ("plain": no window memory) if that does not hold.
// Results are never blocked behind this point: a group is only started when the result FIFO has room for it (credits).
module npu_seq #(
    parameter N    = 8,
    parameter RQ   = 8,
    parameter WAW  = 10,
    parameter AW   = 20,
    parameter DWK  = 8,
    parameter KHM  = 32,
    parameter CR   = 32,                          // result FIFO words
    parameter MLAT = 4
) (
    input  wire           clk, rst,
    input  wire           go,                     // exe is valid from the next cycle on
    input  wire [31*32-1:0] exe,
    input  wire           half,
    input  wire           pop,                    // a word has left the result FIFO
    input  wire           w_idle,                 // and the last one is in the local buffer
    output wire           idle,
    output wire           fast,
    output wire           r_en,
    output wire [AW-1:0]  r_addr,
    // with the data
    output wire           a_mac, a_opa, a_opb, a_cp,   // pixel for the array, first / second operand, copy
    output wire           a_inr, a_do, a_first, a_last,
    output wire [4:0]     a_row,
    output wire [N-1:0]   a_mask, a_omask,
    output wire [AW-1:0]  a_oa,
    output wire [5:0]     a_grp,
    output wire [WAW-1:0] w_addr,                 // weight buffer address, two cycles before the data
    output wire           tbl_v,                  // table pass
    output wire [7:0]     tbl_i
);
  localparam LN = $clog2(N);
  localparam CONV = 3'd0, DW = 3'd1, POOL = 3'd2, ADD = 3'd3, COPY = 3'd4;
  wire [2:0]  mode = exe[32+:3];
  wire        fill = exe[32+4], raw = exe[32+16], share = exe[32+18], unary = exe[32+19], tabmem = exe[32+20], mul = exe[32+21], keep = exe[32+23], plain = exe[32+25], wrap = exe[32+27];
  wire [AW-1:0] r_in = exe[2*32+:AW], r_in2 = exe[3*32+:AW], r_out = exe[4*32+:AW];
  wire [AW-1:0] r_row = exe[14*32+:AW], r_rowstep = exe[15*32+:AW], r_colstep = exe[16*32+:AW], r_outpix = exe[17*32+:AW], r_len = exe[19*32+:AW];
  wire [11:0] ih = exe[9*32+16+:12], iw = exe[9*32+:12], oh = exe[10*32+16+:12], ow = exe[10*32+:12];
  wire [12:0] ic = exe[11*32+16+:13];
  wire [9:0]  oc = exe[11*32+:10];
  wire [7:0]  kh = exe[12*32+24+:8], kw = exe[12*32+16+:8], sh = exe[12*32+8+:8], sw = exe[12*32+:8];
  wire [11:0] pt = exe[13*32+16+:12], pl = exe[13*32+:12], dh = exe[28*32+16+:12], dw = exe[28*32+:12];
  wire [AW-1:0] r_kstep = exe[29*32+:AW], r_outrow = exe[30*32+:AW];
  wire lanewise = (mode == DW) || (mode == POOL);
  assign fast = (mode == DW) && !share && !plain && (kw <= DWK) && (kh <= KHM);

  localparam IDLE = 3'd0, INIT = 3'd1, TABLE = 3'd2, RUN = 3'd3, DRAIN = 3'd4;
  reg [2:0] st;
  assign idle = (st == IDLE);

  // constants of the job, registered in INIT
  reg [9:0] cw_last;
  reg [5:0] og_last;
  reg [N-1:0] tail_ic, tail_oc;
  reg [2:0] need, space;                          // FIFO words per group; cycles between groups - 1
  reg small_s;
  reg [AW-1:0] gstep;

  reg [11:0] ox, oy;
  reg signed [13:0] ix, iy, ix0, iy0;             // position in the image; kernel and padding may lie outside by up to 4095
  reg [7:0] kx, ky;
  reg [9:0] cw;
  reg [5:0] g;
  reg [AW-1:0] p_oy, p_ox, p_g, p_ky, p_kx, cur, o_pix, o_g, o_row, o_top, left;
  reg [11:0] ph;                                  // set of interleaved columns: output column modulo dw
  reg [4:0] ph_row;                               // its first row in the window memory
  reg warm;                                       // each set has had its first window
  reg [WAW-1:0] wa, wg;
  reg [8:0] tcnt;
  reg opb;
  reg [AW-1:0] bp;                                // offset in the second operand, which may be shorter and repeat (job flag 27, register 15 bytes)
  wire [AW-1:0] n_bp = bp + N;
  reg [2:0] sp;
  reg [5:0] cr;

  // request register
  localparam KMAC = 0, KOPA = 1, KOPB = 2, KCP = 3;
  reg rd_v;                                       // a slot of the pipeline is in use (a fill reads nothing)
  reg [AW-1:0] rd_a;
  reg [3:0] t_k;
  reg t_inr, t_do, t_first, t_last;
  reg [4:0] t_row;
  reg [N-1:0] t_mask, t_omask;
  reg [AW-1:0] t_oa;
  reg [5:0] t_grp;
  reg [WAW-1:0] t_wa;
  assign r_en = rd_v && !(t_k[KCP] && fill);
  assign r_addr = rd_a;

  wire cw_l = (cw == cw_last), kx_l = (kx == kw - 8'd1), ky_l = (ky == kh - 8'd1), g_l = (g == og_last);
  wire ox_l = (ox == ow - 12'd1), oy_l = (oy == oh - 12'd1);
  wire inr = (iy >= 0) && (iy < $signed({2'b0, ih})) && (ix >= 0) && (ix < $signed({2'b0, iw}));
  wire first = fast ? (kx_l && ky == 0) : (cw == 0) && (kx == 0) && (ky == 0);
  wire last  = fast ? (kx_l && ky_l) : cw_l && kx_l && ky_l;
  wire credit = (cr >= {3'b0, need});
  wire mac_mode = (mode == CONV) || lanewise;
  wire run_mac = (st == RUN) && mac_mode && (!first || credit) && (!last || sp == 0);
  wire el_last = opb || unary;
  wire run_el = (st == RUN) && (mode == ADD) && (el_last ? (sp == 0) : 1'b1) && ((opb && !unary) || credit);
  wire run_cp = (st == RUN) && (mode == COPY) && credit;
  wire take = (run_mac && first) || (run_el && (unary || !opb)) || run_cp;
  wire [N-1:0] tail_ln = (left >= N) ? {N{1'b1}} : ~({N{1'b1}} << left[LN-1:0]);

  wire [AW-1:0] n_kx = p_kx + r_kstep, n_ky = p_ky + r_row, n_g = p_g + (lanewise ? N : 0), n_ox = p_ox + r_colstep, n_oy = p_oy + r_rowstep;
  wire signed [13:0] sws = $signed({6'b0, sw}), shs = $signed({6'b0, sh}), ix_s = -$signed({2'b0, pl}), iy_s = -$signed({2'b0, pt});
  wire signed [13:0] dws = $signed({2'b0, dw}), dhs = $signed({2'b0, dh});
  wire dil = (dw != 12'd1), ph_l = (ph == dw - 12'd1);
  wire [AW-1:0] n_new = dil ? p_kx + r_colstep : n_kx;             // fast: from the newest column of a window to the next column that is needed
  wire [WAW-1:0] wbase = {half, {(WAW-1){1'b0}}};
  wire [AW-1:0] n_top = o_top + r_outrow;

  always @(posedge clk) begin
    rd_v <= 1'b0;
    if (sp != 0) sp <= sp - 3'd1;
    case (st)
      IDLE: if (go) st <= INIT;

      INIT: begin
        cw_last <= lanewise ? 10'd0 : ((ic + (N - 1)) >> LN) - 10'd1;
        og_last <= ((oc + (N - 1)) >> LN) - 10'd1;
        tail_ic <= (lanewise || ic[LN-1:0] == 0) ? {N{1'b1}} : ~({N{1'b1}} << ic[LN-1:0]);
        tail_oc <= (oc[LN-1:0] == 0) ? {N{1'b1}} : ~({N{1'b1}} << oc[LN-1:0]);
        need <= raw ? 3'd4 : 3'd1;
        space <= raw ? 3'd3 : N / RQ - 1;
        small_s <= (sw <= kw);
        gstep <= raw ? 4 * N : N;
        {ox, oy, kx, ky, cw, g, tcnt, opb, sp, ph, ph_row, warm} <= 0;
        p_oy <= r_in; p_ox <= r_in; p_g <= r_in; p_ky <= r_in; p_kx <= r_in; cur <= r_in;
        o_pix <= r_out; o_g <= r_out; o_row <= r_out; o_top <= r_out;
        ix0 <= ix_s; ix <= ix_s; iy0 <= iy_s; iy <= iy_s;
        left <= r_len; bp <= 0;
        wa <= wbase; wg <= wbase;
        st <= (mode == ADD && !mul && !tabmem && !keep) ? TABLE : RUN;
      end

      TABLE: begin                                // both ADD tables (or the one of a unary function), one entry per cycle
        tcnt <= tcnt + 9'd1;
        if (tcnt == 9'd270) st <= RUN;            // 256 entries + pipeline latency
      end

      RUN: begin
        t_k <= 0; t_mask <= tail_ic; t_inr <= 1'b1; t_do <= 1'b1; t_first <= 1'b1; t_last <= 1'b1; t_row <= ky[4:0] + ph_row;
        t_oa <= o_g; t_omask <= tail_ln; t_grp <= g; t_wa <= wa; rd_a <= cur;
        if (run_mac) begin
          rd_v <= 1'b1; t_k[KMAC] <= 1'b1;
          t_mask <= cw_l ? tail_ic : {N{1'b1}};
          t_inr <= inr; t_first <= first; t_last <= last; t_do <= !fast || kx_l;
          t_omask <= g_l ? tail_oc : {N{1'b1}};
          if (last) sp <= space;
        end
        if (run_mac && !fast) begin
          wa <= wa + 1'b1;
          cw <= cw_l ? 10'd0 : cw + 10'd1;
          cur <= cur + N;
          if (cw_l) begin
            if (!kx_l) begin
              kx <= kx + 8'd1; ix <= ix + dws; p_kx <= n_kx; cur <= n_kx;
            end else begin
              kx <= 0; ix <= ix0;
              if (!ky_l) begin
                ky <= ky + 8'd1; iy <= iy + dhs; p_ky <= n_ky; p_kx <= n_ky; cur <= n_ky;
              end else begin
                ky <= 0; iy <= iy0;
                if (!g_l) begin
                  g <= g + 6'd1; o_g <= o_g + gstep;
                  if (share) wa <= wbase;
                  p_g <= n_g; p_ky <= n_g; p_kx <= n_g; cur <= n_g;
                end else begin
                  g <= 0; wa <= wbase;
                  if (!ox_l) begin
                    ox <= ox + 12'd1; ix0 <= ix0 + sws; ix <= ix0 + sws;
                    p_ox <= n_ox; p_g <= n_ox; p_ky <= n_ox; p_kx <= n_ox; cur <= n_ox;
                    o_pix <= o_pix + r_outpix; o_g <= o_pix + r_outpix;
                  end else begin
                    ox <= 0; ix0 <= ix_s; ix <= ix_s;
                    oy <= oy + 12'd1; iy0 <= iy0 + shs; iy <= iy0 + shs;
                    p_oy <= n_oy; p_ox <= n_oy; p_g <= n_oy; p_ky <= n_oy; p_kx <= n_oy; cur <= n_oy;
                    o_top <= n_top; o_pix <= n_top; o_g <= n_top;
                    if (oy_l) st <= DRAIN;
                  end
                end
              end
            end
          end
        end
        if (run_mac && fast) begin                // p_kx: row 0 of the current column; p_ox: first column of this window
          if (!ky_l) begin
            ky <= ky + 8'd1; iy <= iy + dhs; cur <= cur + r_row; wa <= wa + 1'b1;
          end else begin
            ky <= 0; iy <= iy0; wa <= wg;
            if (!kx_l) begin
              kx <= kx + 8'd1; ix <= ix + dws; p_kx <= n_kx; cur <= n_kx;
            end else if (!ox_l) begin
              ox <= ox + 12'd1; o_g <= o_g + r_outpix;
              ix0 <= ix0 + sws; p_ox <= n_ox;
              ph <= ph_l ? 12'd0 : ph + 12'd1; ph_row <= ph_l ? 5'd0 : ph_row + kh[4:0];
              if (ph_l) warm <= 1'b1;
              if (small_s && (warm || ph_l)) begin kx <= kw - sw; ix <= ix + 14'sd1; p_kx <= n_new; cur <= n_new; end      // the windows overlap or touch
              else begin kx <= 0; ix <= ix0 + sws; p_kx <= n_ox; cur <= n_ox; end
            end else begin
              ox <= 0; kx <= 0; ix <= ix_s; ix0 <= ix_s;
              ph <= 0; ph_row <= 0; warm <= 1'b0;
              if (!g_l) begin
                g <= g + 6'd1; wg <= wg + kh; wa <= wg + kh;
                p_g <= n_g; p_ox <= n_g; p_kx <= n_g; cur <= n_g;
                o_row <= o_row + gstep; o_g <= o_row + gstep;
              end else begin
                g <= 0; wg <= wbase; wa <= wbase;
                oy <= oy + 12'd1; iy0 <= iy0 + shs; iy <= iy0 + shs;
                p_oy <= n_oy; p_g <= n_oy; p_ox <= n_oy; p_kx <= n_oy; cur <= n_oy;
                o_top <= n_top; o_row <= n_top; o_g <= n_top;
                if (oy_l) st <= DRAIN;
              end
            end
          end
        end
        if (run_el) begin
          rd_v <= 1'b1; rd_a <= (opb && !unary) ? r_in2 + bp : cur;
          t_k[KOPA] <= !el_last; t_k[KOPB] <= el_last; t_grp <= 0;
          opb <= !opb && !unary;
          if (el_last) begin
            cur <= cur + N; o_g <= o_g + N; left <= left - N; sp <= space;
            bp <= (wrap && n_bp == r_rowstep) ? {AW{1'b0}} : n_bp;
            if (left <= N) st <= DRAIN;
          end
        end
        if (run_cp) begin
          rd_v <= 1'b1; t_k[KCP] <= 1'b1;
          cur <= cur + N; o_g <= o_g + N; left <= left - N;
          if (left <= N) begin
            left <= r_len;
            p_ox <= n_ox; cur <= n_ox;
            o_pix <= o_pix + r_outpix; o_g <= o_pix + r_outpix;
            ox <= ox + 12'd1;
            if (ox_l) begin ox <= 0; oy <= oy + 12'd1; if (oy_l) st <= DRAIN; end
          end
        end
      end

      DRAIN: if (cr == CR && w_idle && !rd_v) st <= IDLE;      // every group has been written
      default: st <= IDLE;
    endcase
    cr <= cr - (take ? {3'b0, need} : 6'd0) + {5'b0, pop};
    if (rst) begin st <= IDLE; cr <= CR; rd_v <= 1'b0; sp <= 0; end
  end
  assign tbl_v = (st == TABLE) && !tcnt[8];
  assign tbl_i = tcnt[7:0];

  // tags travel with the reads
  localparam TGW = 4 + 4 + 5 + 2 * N + AW + 6;
  reg [TGW-1:0] tag[0:MLAT-1];
  reg [WAW-1:0] tw[0:MLAT-3];
  reg [MLAT-1:0] tv;
  integer k;
  always @(posedge clk) begin
    tag[0] <= {t_k, t_inr, t_do, t_first, t_last, t_row, t_mask, t_omask, t_oa, t_grp};
    tw[0] <= t_wa;
    for (k = 1; k < MLAT; k = k + 1) tag[k] <= tag[k-1];
    for (k = 1; k < MLAT - 2; k = k + 1) tw[k] <= tw[k-1];
    tv <= rst ? {MLAT{1'b0}} : {tv[MLAT-2:0], rd_v};
  end
  wire [3:0] a_k;
  assign {a_k, a_inr, a_do, a_first, a_last, a_row, a_mask, a_omask, a_oa, a_grp} = tag[MLAT-1];
  assign {a_cp, a_opb, a_opa, a_mac} = a_k & {4{tv[MLAT-1]}};
  assign w_addr = tw[MLAT-3];
endmodule
