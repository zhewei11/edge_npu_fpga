// SPDX-License-Identifier: Apache-2.0
// npu_engine: one array of N x N multipliers with everything it needs to run jobs from its local buffer.
//
//   job registers -> npu_loader (weights of the next job) -> npu_seq -> npu_pe_array -> npu_post -> local buffer
//
// Job registers 1-27 and results are those of npu_core.v (npu_soc/rtl), bit-exact with TFLite Micro, except 13 = {padding top, left}, 16 bits each.
// 28 = {row, column dilation}, 29 = bytes from one kernel column to the next, 30 = bytes from one output row to the next. Register 0 = 1 starts the job.
// Flag 27 of register 1 (element-wise jobs): the second operand is register 15 bytes long, a multiple of N, and is used again and again.
// Two jobs overlap: one is computed, the next one is loaded. job_free: the registers may be written.
module npu_engine #(
    parameter N    = 8,
    parameter RQ   = 8,
    parameter WAW  = 10,
    parameter AW   = 20
) (
    input  wire           clk, rst,
    input  wire           reg_we,
    input  wire [4:0]     reg_addr,
    input  wire [31:0]    reg_wdata,
    output wire           job_free, busy,
    output wire           r_en,
    output wire [AW-1:0]  r_addr,
    input  wire [8*N-1:0] r_data,
    output wire           p_en,
    output wire [AW-1:0]  p_addr,
    input  wire           p_ack,
    input  wire [8*N-1:0] p_data,
    output wire           w_en,
    output wire [AW-1:0]  w_addr,
    output wire [N-1:0]   w_be,
    output wire [8*N-1:0] w_data,
    input  wire           w_ack
);
  localparam JW = 31 * 32, DWK = 8, KHM = 32, CR = 32;
  localparam PEW = (RQ >= 4) ? 8 : 9;             // two halves of 512 / RQ channels, and 256 table entries
  localparam S = (N <= 16) ? 2 : 3, LAT = S + 3;
  localparam CONV = 3'd0, DW = 3'd1, POOL = 3'd2, ADD = 3'd3;

  reg [JW-1:0] job, exe;
  reg job_v, x_half;
  wire x_idle, ready, half;
  wire take = ready && x_idle;
  wire start = reg_we && (reg_addr == 5'd0);
  assign job_free = !job_v && !start;
  assign busy = job_v || start || !x_idle;
  always @(posedge clk) begin
    if (reg_we && reg_addr != 5'd0 && reg_addr != 5'd31) job[reg_addr*32+:32] <= reg_wdata;
    if (start && reg_wdata[0]) job_v <= 1'b1;
    if (take) begin job_v <= 1'b0; exe <= job; x_half <= half; end
    if (rst) job_v <= 1'b0;
  end

  wire [2:0] mode = exe[32+:3];
  wire ones = exe[32+17], unary = exe[32+19], mul = exe[32+21], prelu = exe[32+26];
  wire is_mac = (mode == CONV) || (mode == DW), table_op = (mode == ADD) && !mul;

  wire wb_we, wb_spread, wb_share, pr_we, pr_table;
  wire [N-1:0] wb_lane, wb_col;
  wire [WAW-1:0] wb_addr, wq_addr;
  wire [1:0] pr_sel;
  wire [PEW-1:0] pr_entry;
  wire [3:0] pr_part;
  wire [8*N*N-1:0] w_q;
  npu_loader #(.N(N), .RQ(RQ), .WAW(WAW), .AW(AW), .DWK(DWK), .KHM(KHM), .PEW(PEW)) i_loader (
      .clk(clk), .rst(rst), .v(job_v), .job(job), .x_idle(x_idle), .x_uses(is_mac || table_op), .x_whole(exe[32+24] || table_op),
      .ready(ready), .half(half), .take(take), .p_en(p_en), .p_addr(p_addr), .p_ack(p_ack), .p_data(p_data),
      .wb_we(wb_we), .wb_lane(wb_lane), .wb_col(wb_col), .wb_spread(wb_spread), .wb_share(wb_share), .wb_addr(wb_addr),
      .pr_we(pr_we), .pr_table(pr_table), .pr_sel(pr_sel), .pr_entry(pr_entry), .pr_part(pr_part));
  npu_wbuf #(.N(N), .WAW(WAW)) i_wbuf (
      .clk(clk), .we(wb_we), .lane(wb_lane), .col(wb_col), .spread(wb_spread), .share(wb_share), .waddr(wb_addr), .wdata(p_data), .raddr(wq_addr), .q(w_q));

  wire fast, a_mac, a_opa, a_opb, a_cp, a_inr, a_do, a_first, a_last, tbl_v, pop;
  wire [4:0] a_row;
  wire [N-1:0] a_mask, a_omask;
  wire [AW-1:0] a_oa;
  wire [5:0] a_grp;
  wire [7:0] tbl_i;
  npu_seq #(.N(N), .RQ(RQ), .WAW(WAW), .AW(AW), .DWK(DWK), .KHM(KHM), .CR(CR)) i_seq (
      .clk(clk), .rst(rst), .go(take), .exe(exe), .half(x_half), .pop(pop), .w_idle(!w_en), .idle(x_idle), .fast(fast), .r_en(r_en), .r_addr(r_addr),
      .a_mac(a_mac), .a_opa(a_opa), .a_opb(a_opb), .a_cp(a_cp), .a_inr(a_inr), .a_do(a_do), .a_first(a_first), .a_last(a_last), .a_row(a_row),
      .a_mask(a_mask), .a_omask(a_omask), .a_oa(a_oa), .a_grp(a_grp), .w_addr(wq_addr), .tbl_v(tbl_v), .tbl_i(tbl_i));

  wire o_v;
  wire [32*N-1:0] o_val;
  npu_pe_array #(.N(N), .DWK(DWK), .KHM(KHM), .LAT(LAT)) i_array (
      .clk(clk), .rst(rst), .conv(mode == CONV), .pool(mode == POOL), .ones(ones), .fast(fast), .mul(mul && mode == ADD), .prelu(prelu && mul && mode == ADD), .unary(unary), .table_op(table_op),
      .x_off(exe[20*32+:9]), .a_off(exe[26*32+:9]), .b_off(exe[27*32+:9]), .kw(exe[12*32+16+:8]),
      .a_mac(a_mac), .a_opa(a_opa), .a_opb(a_opb), .a_inr(a_inr), .a_do(a_do), .a_first(a_first), .a_last(a_last), .a_row(a_row), .a_mask(a_mask),
      .a_data(r_data), .w_q(w_q), .o_v(o_v), .o_val(o_val));

  // where the result goes travels along with the array's pipeline
  reg [AW+N+6-1:0] dest[0:LAT-1];
  integer k;
  always @(posedge clk) begin
    dest[0] <= {a_oa, a_omask, a_grp};
    for (k = 1; k < LAT; k = k + 1) dest[k] <= dest[k-1];
  end
  wire [AW-1:0] o_addr;
  wire [N-1:0] o_mask;
  wire [5:0] o_grp;
  assign {o_addr, o_mask, o_grp} = dest[LAT-1];

  npu_post #(.N(N), .RQ(RQ), .AW(AW), .PEW(PEW), .CR(CR)) i_post (
      .clk(clk), .rst(rst), .exe(exe), .half(x_half), .o_v(o_v), .o_val(o_val), .o_addr(o_addr), .o_mask(o_mask), .o_grp(o_grp),
      .c_v(a_cp), .c_addr(a_oa), .c_mask(a_omask), .c_data(exe[32+4] ? {N{exe[32+8+:8]}} : r_data), .tbl_v(tbl_v), .tbl_i(tbl_i),
      .pr_we(pr_we), .pr_table(pr_table), .pr_sel(pr_sel), .pr_entry(pr_entry), .pr_part(pr_part), .pr_data(p_data),
      .w_en(w_en), .w_addr(w_addr), .w_be(w_be), .w_data(w_data), .w_ack(w_ack), .pop(pop));
endmodule
