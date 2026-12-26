// SPDX-License-Identifier: Apache-2.0
// DMA of the coprocessor: 2-D transfers of any alignment between DRAM (AXI, XB bytes per word) and a local buffer.
// Transfers overlap: the bursts of the next one are requested while the data of up to 4 before it is still on its way, so that a
// row of small transfers costs the latency of the memory once and not once each. Data moves in the order of the transfers.

// npu_dma_plan: turns `rows` blocks of `len` bytes, `estep` bytes apart, into AXI bursts of whole words that
// respect MAXB and 4 KB pages. Every row is checked against the region first; a violation stops the plan (err).
module npu_dma_plan #(
    parameter PAW  = 49,
    parameter MAXB = 16,
    parameter XB   = 8,
    parameter OW   = 48, LW = 24, RW = 16, EW = 32     // offsets, bytes per row, rows, step; others only in sim/check_rtl.sh
) (
    input  wire            clk, rst, start,
    input  wire [PAW-1:0]  base,
    input  wire [OW-1:0]   size, off,
    input  wire [LW-1:0]   len,
    input  wire [RW-1:0]   rows,
    input  wire [EW-1:0]   estep,
    input  wire            hold,                  // too many bursts in flight
    input  wire            stop,                  // request nothing more
    output reg             a_valid,
    output reg             a_new,                 // the first cycle of a request
    output wire [PAW-1:0]  a_addr,
    output reg  [7:0]      a_beats,
    input  wire            a_ready,
    output wire            busy,
    output reg             err                    // pulse
);
  localparam LX = $clog2(XB);
  localparam IDLE = 2'd0, ROW = 2'd1, PLAN = 2'd2, ISSUE = 2'd3;
  reg [1:0] st;
  reg [PAW-1:0] b;
  reg [OW-1:0] sz, o;
  reg [LW-1:0] l;
  reg [RW-1:0] r;
  reg [EW-1:0] es;
  reg [PAW-1:LX] beat;
  reg [LW:0] left;                                     // words
  wire [OW:0] row_end = {1'b0, o} + l;
  wire [PAW-1:0] pa = b + o;
  wire [LW:0] span = {1'b0, l} + pa[LX-1:0] + (XB - 1);
  wire [12:0] page = (4096 / XB) - beat[11:LX];        // words up to the next 4 KB boundary
  wire [7:0] n1 = (left > MAXB) ? MAXB[7:0] : left[7:0];
  assign busy = (st != IDLE);
  assign a_addr = {beat, {LX{1'b0}}};
  always @(posedge clk) begin
    err <= 1'b0;
    a_new <= 1'b0;
    case (st)
      IDLE: if (start) begin b <= base; sz <= size; o <= off; l <= len; r <= rows; es <= estep; st <= ROW; end
      ROW: begin
        beat <= pa[PAW-1:LX];
        left <= span >> LX;
        if (row_end > {1'b0, sz}) begin err <= 1'b1; st <= IDLE; end else st <= PLAN;
      end
      PLAN: if (stop) st <= IDLE;
            else if (!hold) begin a_beats <= ({5'b0, n1} > page) ? page[7:0] : n1; a_valid <= 1'b1; a_new <= 1'b1; st <= ISSUE; end
      ISSUE: if (a_ready) begin
        a_valid <= 1'b0;
        beat <= beat + a_beats;
        left <= left - a_beats;
        if (left != a_beats) st <= PLAN;
        else begin
          r <= r - 1'b1;
          o <= o + {{(OW-EW){es[EW-1]}}, es};
          st <= (r == 1) ? IDLE : ROW;
        end
      end
    endcase
    if (rst) begin st <= IDLE; a_valid <= 1'b0; a_new <= 1'b0; end
  end
`ifdef FORMAL                                          // proved for every transfer, of any length: npu_soc/sim/check_rtl.sh
  localparam FW = PAW + 2 - LX;                        // in AXI words: from the first to behind the last one that the region touches
  wire [PAW+1:0] f_end = {2'b0, b} + sz, f_up = f_end + (XB - 1);
  wire [FW-1:0] f_a = {2'b0, beat}, f_from = {2'b0, b[PAW-1:LX]}, f_to = f_up[PAW+1:LX];
  reg f_run = 1'b0, f_held = 1'b0;
  reg [PAW-1:0] f_addr;
  reg [7:0] f_beats;
  always @(posedge clk) begin
    f_run <= 1'b1;
    f_held <= a_valid && !a_ready && !rst; f_addr <= a_addr; f_beats <= a_beats;
    if (!f_run) assume (rst);
    if (start) assume (len != 0 && rows != 0 && {2'b0, base} + size <= {2'b01, {PAW{1'b0}}});          // npu_cmd drops empty blocks; the region is memory
    if (f_run) begin
      if (a_valid) begin
        assert (a_beats != 0 && a_beats <= MAXB);
        assert ({1'b0, beat[11:LX]} + a_beats <= 4096 / XB);
        assert (f_a >= f_from && f_a + a_beats <= f_to);
      end
      if (f_held) assert (a_valid && a_addr == f_addr && a_beats == f_beats);
      // so that it holds from any state
      assert (a_valid == (st == ISSUE));
      if (st != IDLE) assert (l != 0 && f_end <= {2'b01, {PAW{1'b0}}});
      if (st == PLAN || st == ISSUE) assert (left != 0 && f_a >= f_from && f_a + left <= f_to);
      if (st == ISSUE) assert (a_beats <= left);
    end
  end
`endif
endmodule

// npu_dma_beats: for each word of the same transfer, its local address and which of its bytes belong to it.
module npu_dma_beats #(parameter AW = 20, parameter XB = 8) (
    input  wire          clk, rst, start, next,    // start: also together with the last `next` of the transfer before
    input  wire [$clog2(XB)-1:0] e_off, estep,     // external address and step, modulo XB
    input  wire [AW-1:0] local_a, lstep,
    input  wire [23:0]   len,
    input  wire [15:0]   rows,
    output reg  [AW-1:0] addr,
    output wire [XB-1:0] be,
    output wire          last,                     // of the transfer
    output reg           active
);
  localparam LX = $clog2(XB);
  reg [LX-1:0] e, es;
  reg [AW-1:0] row_a, ls;
  reg [23:0] l;
  reg [24:0] left;                                 // bytes from addr to the end of the row
  reg [15:0] r;
  reg first;
  wire [LX-1:0] e_n = e + es;
  wire [AW-1:0] row_n = row_a + ls;
  assign last = active && (left <= XB) && (r == 16'd1);
  assign be = (first ? {XB{1'b1}} << e : {XB{1'b1}}) & ((left >= XB) ? {XB{1'b1}} : ~({XB{1'b1}} << left[LX-1:0]));
  always @(posedge clk) begin
    if (start) begin
      e <= e_off; es <= estep; row_a <= local_a; ls <= lstep; l <= len; r <= rows; first <= 1'b1;
      addr <= local_a - e_off; left <= {1'b0, len} + e_off; active <= 1'b1;
    end else if (next) begin
      if (left > XB) begin addr <= addr + XB; left <= left - XB; first <= 1'b0; end
      else begin
        e <= e_n; row_a <= row_n; r <= r - 16'd1; first <= 1'b1;
        addr <= row_n - e_n; left <= {1'b0, l} + e_n;
        if (r == 16'd1) active <= 1'b0;
      end
    end
    if (rst) active <= 1'b0;
  end
endmodule

// npu_dma_queue: transfers that wait for their turn; `go` takes the first one.
module npu_dma_queue #(parameter W = 1, parameter LD = 3) (
    input  wire         clk, rst, flush, push, go,
    input  wire [W-1:0] d,
    output wire [W-1:0] q,
    output wire         some, room
);
  reg [W-1:0] mem[0:(1<<LD)-1];
  reg [LD-1:0] w, r;
  reg [LD:0] n;
  assign q = mem[r];
  assign some = (n != 0);
  assign room = !n[LD];
  always @(posedge clk) begin
    if (push) begin mem[w] <= d; w <= w + 1'b1; end
    if (go) r <= r + 1'b1;
    n <= n + push - go;
    if (rst || (flush && !push)) begin n <= 0; w <= 0; r <= 0; end
  end
endmodule

// npu_load_dma: DRAM -> local buffers. Up to 8 transfers are queued. Data is written the moment it arrives.
module npu_load_dma #(parameter PAW = 49, parameter AW = 20, parameter XB = 8, parameter MAXB = 16, parameter OST = 16, parameter CORES = 1) (
    input  wire             clk, rst,
    input  wire             flush,                 // drop what has not been started
    input  wire             push,
    input  wire [PAW-1:0]   base,                  // of the region of the transfer pushed
    input  wire [47:0]      size, off,
    input  wire [23:0]      len,
    input  wire [15:0]      rows,
    input  wire [31:0]      estep,
    input  wire [AW-1:0]    local_a, lstep,
    input  wire [CORES-1:0] cores,                 // the same data may go to several local buffers
    output wire             room, busy, err,
    output wire             ar_valid,
    output wire [PAW-1:0]   ar_addr,
    output wire [7:0]       ar_beats,
    input  wire             ar_ready,
    input  wire             r_valid, r_last,
    output wire [CORES-1:0] l_en,
    output wire [AW-1:0]    l_addr,
    output wire [XB-1:0]    l_be
);
  localparam LW = PAW + 48 + 48 + 24 + 16 + 32 + 2 * AW + CORES;
  wire some;
  reg  [5:0] ost;                                  // bursts requested, last word not yet here
  reg  [CORES-1:0] to;
  wire [PAW-1:0] d_base; wire [47:0] d_size, d_off; wire [23:0] d_len; wire [15:0] d_rows; wire [31:0] d_es; wire [AW-1:0] d_ls, d_loc; wire [CORES-1:0] d_to;
  localparam LX = $clog2(XB), BW = 2 * LX + 24 + 16 + 2 * AW + CORES;
  wire p_busy, b_some, b_room, b_last, b_act;
  wire active = p_busy || (ost != 0);
  wire go = some && !p_busy && b_room && !flush && !err;       // its bursts
  wire b_go = b_some && (!b_act || (b_last && r_valid));       // its data
  wire clear = !active && !go;                                 // what a transfer that failed has left behind
  assign busy = active || some || push;
  npu_dma_queue #(.W(LW)) i_queue (.clk(clk), .rst(rst), .flush(flush), .push(push), .go(go), .d({base, size, off, len, rows, estep, lstep, local_a, cores}),
      .q({d_base, d_size, d_off, d_len, d_rows, d_es, d_ls, d_loc, d_to}), .some(some), .room(room));
  npu_dma_plan #(.PAW(PAW), .MAXB(MAXB), .XB(XB)) i_plan (.clk(clk), .rst(rst), .start(go), .base(d_base), .size(d_size), .off(d_off), .len(d_len),
      .rows(d_rows), .estep(d_es), .hold(ost >= OST), .stop(flush), .a_valid(ar_valid), .a_new(), .a_addr(ar_addr), .a_beats(ar_beats), .a_ready(ar_ready), .busy(p_busy), .err(err));
  wire [LX-1:0] d_byte = d_base[LX-1:0] + d_off[LX-1:0];        // where the transfer begins in an AXI word: the region may start anywhere
  wire [LX-1:0] b_off, b_es; wire [23:0] b_len; wire [15:0] b_rows; wire [AW-1:0] b_ls, b_loc; wire [CORES-1:0] b_to;
  npu_dma_queue #(.W(BW), .LD(2)) i_data (.clk(clk), .rst(rst), .flush(clear), .push(go), .go(b_go), .d({d_byte, d_es[LX-1:0], d_len, d_rows, d_ls, d_loc, d_to}),
      .q({b_off, b_es, b_len, b_rows, b_ls, b_loc, b_to}), .some(b_some), .room(b_room));
  npu_dma_beats #(.AW(AW), .XB(XB)) i_beats (.clk(clk), .rst(rst || clear), .start(b_go), .next(r_valid), .e_off(b_off), .estep(b_es),
      .local_a(b_loc), .lstep(b_ls), .len(b_len), .rows(b_rows), .addr(l_addr), .be(l_be), .last(b_last), .active(b_act));
  assign l_en = r_valid ? to : {CORES{1'b0}};
  always @(posedge clk) begin
    if (b_go) to <= b_to;
    ost <= ost + {5'b0, ar_valid && ar_ready} - {5'b0, r_valid && r_last};
    if (rst) ost <= 0;
  end
endmodule

// npu_store_dma: one local buffer -> DRAM. Up to 8 transfers are queued. busy until the memory has acknowledged everything.
module npu_store_dma #(parameter PAW = 49, parameter AW = 20, parameter XB = 8, parameter MAXB = 16, parameter OST = 16, parameter CORES = 1) (
    input  wire            clk, rst,
    input  wire            flush, push,
    input  wire [PAW-1:0]  base,
    input  wire [47:0]     size, off,
    input  wire [23:0]     len,
    input  wire [15:0]     rows,
    input  wire [31:0]     estep,
    input  wire [AW-1:0]   local_a, lstep,
    input  wire [CORES-1:0] core,                  // whose local buffer
    output wire            room, waiting, busy, err,   // waiting: more than the last one has still to leave its local buffer
    output reg  [CORES-1:0] from,                  // read now
    output wire [CORES-1:0] from_d,                // whose data arrives now
    output wire            s_en,                   // local buffer: data 4 cycles after the ack
    output wire [AW-1:0]   s_addr,
    input  wire            s_ack,
    input  wire [8*XB-1:0] s_data,
    output wire            aw_valid,
    output wire [PAW-1:0]  aw_addr,
    output wire [7:0]      aw_beats,
    input  wire            aw_ready,
    output wire            w_valid, w_last,
    output wire [8*XB-1:0] w_data,
    output wire [XB-1:0]   w_strb,
    input  wire            w_ready,
    input  wire            b_valid
);
  localparam LW = PAW + 48 + 48 + 24 + 16 + 32 + 2 * AW + CORES;
  reg  [5:0] ost;                                 // bursts not yet acknowledged
  wire p_busy, some;
  wire aw_new;                                    // a burst; its data must not wait until the address is accepted: the memory may want both at once
  localparam LX = $clog2(XB), BW = 2 * LX + 24 + 16 + 2 * AW + CORES;
  wire b_some, b_room, b_last, act, step;
  reg  [3:0] turn;                                // the last word of the transfer before is still in the pipeline of the local buffer
  wire active = p_busy || (ost != 0);
  wire start = some && !p_busy && b_room && !flush && !err;    // its bursts
  wire b_go = b_some && (!act || (b_last && step));            // its data
  wire clear = !active && !start;                              // what a transfer that failed has left behind
  assign waiting = some || push || b_some || (turn != 0);
  assign busy = active || some || push;
  wire [PAW-1:0] d_base; wire [47:0] d_size, d_off; wire [23:0] d_len; wire [15:0] d_rows; wire [31:0] d_es; wire [AW-1:0] d_ls, d_loc; wire [CORES-1:0] d_from;
  npu_dma_queue #(.W(LW)) i_queue (.clk(clk), .rst(rst), .flush(flush), .push(push), .go(start), .d({base, size, off, len, rows, estep, lstep, local_a, core}),
      .q({d_base, d_size, d_off, d_len, d_rows, d_es, d_ls, d_loc, d_from}), .some(some), .room(room));
  wire [LX-1:0] d_byte = d_base[LX-1:0] + d_off[LX-1:0];
  wire [LX-1:0] b_off, b_es; wire [23:0] b_len; wire [15:0] b_rows; wire [AW-1:0] b_ls, b_loc; wire [CORES-1:0] b_from;
  npu_dma_queue #(.W(BW), .LD(2)) i_data (.clk(clk), .rst(rst), .flush(clear), .push(start), .go(b_go), .d({d_byte, d_es[LX-1:0], d_len, d_rows, d_ls, d_loc, d_from}),
      .q({b_off, b_es, b_len, b_rows, b_ls, b_loc, b_from}), .some(b_some), .room(b_room));
  reg  [4*CORES-1:0] fp;
  assign from_d = fp[4*CORES-1-:CORES];
  always @(posedge clk) begin
    if (b_go) from <= b_from;
    fp <= {fp[3*CORES-1:0], from};
    turn <= rst ? 4'd0 : {turn[2:0], b_go && act};
  end
  reg  [7:0] bf[0:15];                            // lengths of the bursts whose data is still to be read
  reg  [4:0] bf_n;
  reg  [3:0] bf_w, bf_r;
  reg  [7:0] cur;
  wire [XB-1:0] be;
  reg  [5:0] free;                                // places in the write FIFO, minus reads in flight
  assign s_en = (cur != 0) && act && (free != 0);
  assign step = s_en && s_ack;
  wire bf_pop = (bf_n != 0) && (cur == 0 || (cur == 8'd1 && step));
  npu_dma_plan #(.PAW(PAW), .MAXB(MAXB), .XB(XB)) i_plan (.clk(clk), .rst(rst), .start(start), .base(d_base), .size(d_size), .off(d_off), .len(d_len),
      .rows(d_rows), .estep(d_es), .hold(ost >= OST), .stop(flush), .a_valid(aw_valid), .a_new(aw_new), .a_addr(aw_addr), .a_beats(aw_beats), .a_ready(aw_ready), .busy(p_busy), .err(err));
  npu_dma_beats #(.AW(AW), .XB(XB)) i_beats (.clk(clk), .rst(rst || clear), .start(b_go), .next(step), .e_off(b_off), .estep(b_es),
      .local_a(b_loc), .lstep(b_ls), .len(b_len), .rows(b_rows), .addr(s_addr), .be(be), .last(b_last), .active(act));
  reg  [3:0] pv, pl;                              // valid / last of the reads in the local buffer pipeline
  reg  [XB-1:0] ps[0:3];
  reg  [9*XB:0] wf[0:31];
  reg  [4:0] wf_w, wf_r;
  reg  [5:0] wf_n;
  wire w_go = w_valid && w_ready;
  integer k;
  always @(posedge clk) begin
    ost <= ost + {5'b0, aw_new} - {5'b0, b_valid};
    if (aw_new) begin bf[bf_w] <= aw_beats; bf_w <= bf_w + 4'd1; end
    if (bf_pop) bf_r <= bf_r + 4'd1;
    bf_n <= bf_n + {4'b0, aw_new} - {4'b0, bf_pop};
    if (bf_pop) cur <= bf[bf_r]; else if (step) cur <= cur - 8'd1;
    pv <= {pv[2:0], step};
    pl <= {pl[2:0], cur == 8'd1};
    ps[0] <= be;
    for (k = 1; k < 4; k = k + 1) ps[k] <= ps[k-1];
    if (pv[3]) begin wf[wf_w] <= {pl[3], ps[3], s_data}; wf_w <= wf_w + 5'd1; end
    if (w_go) wf_r <= wf_r + 5'd1;
    wf_n <= wf_n + {5'b0, pv[3]} - {5'b0, w_go};
    free <= free - {5'b0, step} + {5'b0, w_go};
    if (rst) begin ost <= 0; bf_n <= 0; bf_w <= 0; bf_r <= 0; cur <= 0; pv <= 0; wf_n <= 0; wf_w <= 0; wf_r <= 0; free <= 6'd32; end
  end
  assign w_valid = (wf_n != 0);
  assign {w_last, w_strb, w_data} = wf[wf_r];
endmodule
