// SPDX-License-Identifier: Apache-2.0
// npu_requant: one pipelined TFLite requantiser (1 result / cycle), bit-exact with TFLite Micro's
// default MultiplyByQuantizedMultiplier (TFLITE_SINGLE_ROUNDING = 1):
//   y = (x * mult + 2^(30 - shift)) >> (31 - shift)
// computed as t = ((x << left) * mult) >> 30,  y = ((t >> right) + 1) >> 1  (same value: nested floors).
// raw_o = y (7 cycles, used to build the ADD tables), q_o = clamp(y + out_off) (8 cycles).
module npu_requant (
    input  wire               clk,
    input  wire signed [31:0] x_i,
    input  wire signed [31:0] mult_i,
    input  wire signed [5:0]  shift_i,     // > 0: left shift, < 0: right shift
    input  wire signed [8:0]  out_off_i,
    input  wire signed [7:0]  min_i, max_i,
    output reg  signed [31:0] raw_o,
    output reg  signed [7:0]  q_o          // one cycle after raw_o
);
  reg signed [31:0] x1, m1, m2, x2;
  reg [4:0] e1, e2, e3, e4, e5;
  reg signed [63:0] p3, p4;
  reg signed [33:0] t5, s6;
  wire [4:0] neg = -shift_i[4:0];
  wire signed [33:0] r7 = s6 + 34'sd1;
  wire signed [31:0] sum = raw_o + out_off_i;
  always @(posedge clk) begin
    x1 <= x_i <<< (shift_i[5] ? 5'd0 : shift_i[4:0]);
    m1 <= mult_i;
    e1 <= shift_i[5] ? neg : 5'd0;
    x2 <= x1; m2 <= m1; e2 <= e1;
    p3 <= x2 * m2; e3 <= e2;
    p4 <= p3; e4 <= e3;
    t5 <= p4[63:30]; e5 <= e4;
    s6 <= t5 >>> e5;
    raw_o <= r7[32:1];
    q_o <= (sum > max_i) ? max_i : (sum < min_i) ? min_i : sum[7:0];
  end
endmodule
