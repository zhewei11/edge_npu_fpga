// SPDX-License-Identifier: Apache-2.0
// npu_pe_array: N x N multipliers, an adder tree and an accumulator per lane (row).
//
//   CONV            lane r, column c:  input channel c  x  weight c of filter r
//   depthwise fast  lane r, column c:  channel r of the pixel c steps back  x  its weight; one kernel row per cycle
//   depthwise slow, max pooling, element-wise product: column 0 only
// The window memory keeps the last DWK - 1 pixels of each kernel row.
module npu_pe_array #(
    parameter N   = 8,
    parameter DWK = 8,
    parameter KHM = 32,
    parameter LAT = 5                             // data -> result; set by npu_engine
) (
    input  wire           clk, rst,
    input  wire           conv, pool, ones, fast, mul, prelu, unary, table_op,
    input  wire signed [8:0] x_off, a_off, b_off,
    input  wire [7:0]     kw,
    input  wire           a_mac, a_opa, a_opb, a_inr, a_do, a_first, a_last,
    input  wire [4:0]     a_row,
    input  wire [N-1:0]   a_mask,
    input  wire [8*N-1:0] a_data,
    input  wire [8*N*N-1:0] w_q,
    output wire           o_v,
    output wire [32*N-1:0] o_val                  // accumulators, or {second, first operand} for table look-ups; PRELU: bit 30 flipped if the operand was >= 0
);
  localparam S = LAT - 3;                         // adder tree levels, 4 inputs each

  // input values with the offset; pixels outside the image do not contribute
  wire [9*N-1:0] xb;
  reg  [8*N-1:0] opa;
  genvar r, c, m;
  generate
    for (c = 0; c < N; c = c + 1) begin : g_x
      wire signed [8:0] v = $signed({a_data[c*8+7], a_data[c*8+:8]}) + x_off;
      assign xb[c*9+:9] = (a_inr && a_mask[c]) ? v : pool ? -9'sd128 : 9'sd0;
    end
  endgenerate

  localparam WW = 9 * N * (DWK - 1);
  reg  [WW-1:0] win[0:KHM-1];
  wire [WW-1:0] old = win[a_row];
  wire [WW+9*N-1:0] window = {old, xb};           // column c: c pixels back
  always @(posedge clk) begin
    if (a_mac && fast) win[a_row] <= window[WW-1:0];
    if (a_opa) opa <= a_data;
  end

  reg [LAT-1:0] v, f, l;
  reg [16*N-1:0] ab[0:LAT-1];
  integer k;
  always @(posedge clk) begin
    v <= rst ? {LAT{1'b0}} : {v[LAT-2:0], (a_mac && a_do) || a_opb};
    f <= {f[LAT-2:0], a_first || a_opb};
    l <= {l[LAT-2:0], a_last || a_opb};
    ab[0] <= {a_data, unary ? a_data : opa};
    for (k = 1; k < LAT; k = k + 1) ab[k] <= ab[k-1];
  end
  assign o_v = v[LAT-1] && l[LAT-1];

  // items per tree level
  function integer cnt(input integer s);
    integer i;
    begin
      cnt = N;
      for (i = 0; i < s; i = i + 1) cnt = (cnt + 3) / 4;
    end
  endfunction

  generate
    for (r = 0; r < N; r = r + 1) begin : g_lane
      wire [24*(S+1)*N-1:0] t;                    // level s, item i: s * N + i
      for (c = 0; c < N; c = c + 1) begin : g_pe
        wire signed [8:0] x_c = xb[c*9+:9];
        wire signed [8:0] x_w = (c < DWK) ? window[((c < DWK ? c : 0) * N + r)*9+:9] : 9'sd0;
        wire signed [7:0] w_c = w_q[(r*N+c)*8+:8];
        wire signed [8:0] m_a = $signed({opa[r*8+7], opa[r*8+:8]}) + a_off;
        wire signed [8:0] m_b = (prelu && !m_a[8]) ? 9'sd1 : $signed({a_data[r*8+7], a_data[r*8+:8]}) + b_off;      // slopes for values below 0 only
        reg signed [8:0] x1, w1;
        reg signed [17:0] p2;
        always @(posedge clk) begin
          x1 <= conv ? x_c : (c == 0) ? (mul ? m_a : x_w) : (fast && c < kw) ? x_w : 9'sd0;
          w1 <= (mul && c == 0) ? m_b : (pool || ones) ? 9'sd1 : w_c;
          p2 <= x1 * w1;
        end
        assign t[c*24+:24] = {{6{p2[17]}}, p2};
      end
      genvar i;
      for (c = 0; c < S; c = c + 1) begin : g_level
        for (i = 0; i < N; i = i + 1) begin : g_sum
          if (i < cnt(c + 1)) begin : g_on
            wire [95:0] in;                       // missing inputs are 0
            for (m = 0; m < 4; m = m + 1) begin : g_in
              if (4 * i + m < cnt(c)) begin : g_y assign in[m*24+:24] = t[(c*N+4*i+m)*24+:24]; end
              else begin : g_n assign in[m*24+:24] = 24'd0; end
            end
            reg [23:0] q;
            always @(posedge clk) q <= in[0+:24] + in[24+:24] + in[48+:24] + in[72+:24];
            assign t[((c+1)*N+i)*24+:24] = q;
          end else begin : g_off
            assign t[((c+1)*N+i)*24+:24] = 24'd0;
          end
        end
      end
      wire signed [23:0] sum = t[S*N*24+:24];
      reg signed [31:0] acc;
      reg pos;                                    // PRELU: the operand was not negative (its product may have any sign)
      wire [8:0] m_a = {ab[LAT-2][r*8+7], ab[LAT-2][r*8+:8]} + a_off;
      always @(posedge clk) pos <= prelu && !m_a[8];
      always @(posedge clk) if (v[LAT-2]) begin
        if (f[LAT-2]) acc <= sum;
        else if (pool) acc <= (sum > acc) ? sum : acc;
        else acc <= acc + sum;
      end
      assign o_val[r*32+:32] = table_op ? {16'b0, ab[LAT-1][(N+r)*8+:8], ab[LAT-1][r*8+:8]} : {acc[31], acc[30] ^ pos, acc[29:0]};
    end
  endgenerate
endmodule
