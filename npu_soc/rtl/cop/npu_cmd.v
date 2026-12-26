// SPDX-License-Identifier: Apache-2.0
// npu_cmd: fetches a command list and executes it in order (commands: npu_cop.v).
module npu_cmd #(
    parameter PAW   = 49,
    parameter AW    = 20,
    parameter XB    = 8,
    parameter MAXB  = 16,
    parameter CORES = 1
) (
    input  wire             clk, rst,
    input  wire             door,
    input  wire [31:0]      door_n,
    input  wire [PAW-1:0]   list_a,
    input  wire             failed,
    output reg              busy,
    output wire [2:0]       irq_set,
    output wire             bad_op, starved,
    output reg              bad_list,              // it does not start at a whole AXI word
    output reg  [31:0]      fence, n_cmd,
    // command words from memory
    output wire             ar_valid,
    output wire [PAW-1:0]   ar_addr,
    output wire [7:0]       ar_beats,
    input  wire             ar_ready,
    input  wire             r_valid,
    input  wire [8*XB-1:0]  r_data,
    // engines
    output reg  [CORES-1:0] core_we,
    output reg  [4:0]       core_ra,
    output reg  [31:0]      core_wd,
    input  wire [CORES-1:0] core_free, core_busy,
    // transfers
    output reg              ld_push, st_push,
    output wire [3:0]       d_region,
    output wire [47:0]      d_off,
    output wire [23:0]      d_len,
    output wire [15:0]      d_rows,
    output wire [31:0]      d_estep,
    output wire [AW-1:0]    d_local, d_lstep,
    output wire [CORES-1:0] d_cores,
    input  wire             ld_room, ld_busy, st_room, st_wait, st_busy
);
  localparam CW = XB / 8, LX = $clog2(XB), LC = $clog2(CW);
  // ---- fetch: FIFO of 64 words, written XB bytes at a time
  reg  [63:0] cq[0:63];
  reg  [5:0]  cq_w, cq_r;
  reg  [6:0]  cq_n, cq_fly;                       // words present / requested
  reg  [PAW-1:LX] cf_a;
  reg  [31:0] cf_left, cw_left;                   // bus words to request, command words to execute
  wire [12:0] page = (4096 / XB) - cf_a[11:LX];
  localparam FB = (MAXB * CW > 32) ? 32 / CW : MAXB;     // at most half the FIFO per burst
  wire [7:0]  n1 = (cf_left > FB) ? FB[7:0] : cf_left[7:0];
  assign ar_beats = ({5'b0, n1} > page) ? page[7:0] : n1;
  assign ar_valid = (cf_left != 0) && ({1'b0, cq_n} + {1'b0, cq_fly} + FB * CW <= 64);
  assign ar_addr = {cf_a, {LX{1'b0}}};
  wire        go = ar_valid && ar_ready;
  wire        cq_v = (cq_n != 0) && (cw_left != 0);
  wire [63:0] cw = cq[cq_r];
  wire [7:0]  op = cw[63:56];
  localparam S_IDLE = 3'd0, S_OP = 3'd1, S_ARG1 = 3'd2, S_ARG2 = 3'd3, S_DRAIN = 3'd4;
  reg  [2:0]  cs;
  wire        take;
  integer k;
  always @(posedge clk) begin
    if (r_valid) begin
      for (k = 0; k < CW; k = k + 1) cq[(cq_w + k) & 63] <= r_data[k*64+:64];
      cq_w <= cq_w + CW;
    end
    if (take) begin cq_r <= cq_r + 6'd1; cw_left <= cw_left - 32'd1; end
    cq_n <= cq_n + (r_valid ? CW : 0) - (take ? 1 : 0);
    cq_fly <= cq_fly + (go ? ar_beats * CW : 0) - (r_valid ? CW : 0);
    if (go) begin cf_a <= cf_a + ar_beats; cf_left <= cf_left - {24'b0, ar_beats}; end
    if (door) begin
      cq_w <= 0; cq_r <= 0; cq_n <= 0; cf_a <= list_a[PAW-1:LX]; cw_left <= door_n;
      cf_left <= (list_a[LX-1:0] != 0) ? 32'd0 : (door_n + (CW - 1)) >> LC;
      bad_list <= (list_a[LX-1:0] != 0);
    end
    if (rst || (failed && !door) || (take && cs == S_OP && op == 8'd6)) cf_left <= 0;      // nothing after END is fetched
    if (rst) begin cq_n <= 0; cq_fly <= 0; cw_left <= 0; end
  end

  // ---- execute
  reg [63:0] w0, w1, w2;
  reg        sig_irq, ended;
  wire is_store = w0[56];                         // opcode 3
  // engines meant by REG and WAIT; none given: all
  wire [CORES-1:0] m = (cw[47:40] == 0) ? {CORES{1'b1}} : cw[40+:CORES];
  wire slot_ok = &(core_free | ~m);
  wire idle_ok = !(|(core_busy & m));
  wire wait_ok = !((cw[0] && !idle_ok) || (cw[1] && ld_busy) || (cw[2] && st_busy) || (cw[3] && !slot_ok) || (cw[4] && st_wait));
  wire empty_block = (w1[63:48] == 0) || (w1[47:24] == 0);
  assign take = cq_v && !failed &&
              ((cs == S_OP && ((op == 8'd1) ? slot_ok : (op == 8'd4) ? wait_ok : 1'b1)) || (cs == S_ARG1) ||
               (cs == S_ARG2 && (is_store ? (st_room && !st_push) : (ld_room && !ld_push))));
  wire all_idle = !(|core_busy) && !(|core_we) && !ld_busy && !st_busy && (cq_fly == 0) && (cf_left == 0);
  assign bad_op = take && (cs == S_OP) && (op > 8'd6);
  assign starved = (cs != S_IDLE) && (cs != S_DRAIN) && !cq_v && (cf_left == 0) && (cq_fly == 0) && !failed;   // no END
  assign irq_set = {ended && failed, sig_irq, ended && !failed};
  assign d_region = w0[55:52];
  assign d_off = w0[47:0];
  assign d_rows = w1[63:48];
  assign d_len = w1[47:24];
  assign d_local = w1[AW-1:0];
  assign d_lstep = w2[32+:AW];
  assign d_estep = w2[31:0];
  assign d_cores = (w2[63:56] == 0) ? (is_store ? {{(CORES-1){1'b0}}, 1'b1} : {CORES{1'b1}}) : w2[56+:CORES];
  always @(posedge clk) begin
    core_we <= 0; ld_push <= 1'b0; st_push <= 1'b0; sig_irq <= 1'b0; ended <= 1'b0;
    if (take) n_cmd <= n_cmd + 32'd1;
    case (cs)
      S_IDLE: if (door) begin busy <= 1'b1; cs <= S_OP; n_cmd <= 0; end
      S_OP: if (take) case (op)
        8'd1: begin core_we <= m; core_ra <= cw[36:32]; core_wd <= cw[31:0]; end
        8'd2, 8'd3: begin w0 <= cw; cs <= S_ARG1; end
        8'd5: begin fence <= cw[31:0]; sig_irq <= cw[32]; end
        8'd6: cs <= S_DRAIN;
        default: ;
      endcase
      S_ARG1: if (take) begin w1 <= cw; cs <= S_ARG2; end
      S_ARG2: if (take) begin
        w2 <= cw;
        ld_push <= !is_store && !empty_block;
        st_push <= is_store && !empty_block;
        cs <= S_OP;
      end
      S_DRAIN: if (all_idle && !ended) begin ended <= 1'b1; cs <= S_IDLE; busy <= 1'b0; end
      default: cs <= S_IDLE;
    endcase
    if (failed && cs != S_IDLE && cs != S_DRAIN) cs <= S_DRAIN;
    if (rst) begin cs <= S_IDLE; busy <= 1'b0; fence <= 0; n_cmd <= 0; core_we <= 0; ld_push <= 1'b0; st_push <= 1'b0; sig_irq <= 1'b0; ended <= 1'b0; end
  end
endmodule
