// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// Small synchronous FIFO (first-word fall-through), power-of-two depth.
module dla_sync_fifo #(
    parameter int unsigned WIDTH = 8,
    parameter int unsigned DEPTH = 4,
    localparam int unsigned PW   = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  logic             clk_i,
    input  logic             rst_ni,
    input  logic             push_i,
    input  logic [WIDTH-1:0] data_i,
    input  logic             pop_i,
    output logic [WIDTH-1:0] data_o,
    output logic             empty_o,
    output logic             full_o,
    output logic [     PW:0] count_o
);
  logic [WIDTH-1:0] mem[DEPTH];
  logic [PW-1:0] rptr, wptr;
  logic [PW:0] cnt;

  assign empty_o = (cnt == '0);
  assign full_o  = (cnt == DEPTH[PW:0]);
  assign count_o = cnt;
  assign data_o  = mem[rptr];

  wire do_push = push_i && !full_o;
  wire do_pop = pop_i && !empty_o;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rptr <= '0;
      wptr <= '0;
      cnt  <= '0;
    end else begin
      if (do_push) wptr <= (wptr == PW'(DEPTH - 1)) ? '0 : wptr + 1'b1;
      if (do_pop) rptr <= (rptr == PW'(DEPTH - 1)) ? '0 : rptr + 1'b1;
      cnt <= cnt + {{PW{1'b0}}, do_push} - {{PW{1'b0}}, do_pop};
    end
  end

  always_ff @(posedge clk_i) begin
    if (do_push) mem[wptr] <= data_i;
  end

`ifndef SYNTHESIS
`ifndef VERILATOR
  // pragma translate_off
  always @(posedge clk_i) begin
    if (rst_ni && push_i && full_o) $error("dla_sync_fifo: push on full");
    if (rst_ni && pop_i && empty_o) $error("dla_sync_fifo: pop on empty");
  end
  // pragma translate_on
`endif
`endif
endmodule
