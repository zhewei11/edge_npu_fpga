// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// dla_rstgen: asynchronous-assert / synchronous-deassert reset for one clock domain.
module dla_rstgen #(
    parameter int unsigned STAGES = 3
) (
    input  logic clk_i,
    input  logic rst_ni,  // asynchronous, active low
    output logic rst_no   // synchronous de-assertion to clk_i
);
  (* ASYNC_REG = "TRUE" *) logic [STAGES-1:0] sync_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) sync_q <= '0;
    else sync_q <= {sync_q[STAGES-2:0], 1'b1};
  end

  assign rst_no = sync_q[STAGES-1];
endmodule
