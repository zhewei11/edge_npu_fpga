// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// dla_obi_cdc_port: 32-bit OBI slave (X-HEEP clock) -> 64-bit dla_mem port B
// request (NVDLA core clock).
//
// One transaction in flight; the crossing is a req/ack toggle handshake with
// SYNC_STAGES flip-flops in each direction, so the two clocks can be fully
// asynchronous (and also identical, e.g. in simulation). The payload
// registers are stable while the toggle crosses, so they need no synchroniser
// (set_max_delay -datapath_only in the XDC).
module dla_obi_cdc_port #(
    parameter int unsigned MEM_AW      = 18,
    parameter int unsigned MEM_RD_LAT  = 3,  // dla_mem read latency (cycles)
    parameter int unsigned SYNC_STAGES = 2
) (
    // ---------------- X-HEEP side ----------------
    input  logic        sys_clk_i,
    input  logic        sys_rst_ni,
    input  logic        obi_req_i,
    input  logic        obi_we_i,
    input  logic [ 3:0] obi_be_i,
    input  logic [31:0] obi_addr_i,
    input  logic [31:0] obi_wdata_i,
    output logic        obi_gnt_o,
    output logic        obi_rvalid_o,
    output logic [31:0] obi_rdata_o,

    // ---------------- NVDLA core-clock side ----------------
    input  logic              dla_clk_i,
    input  logic              dla_rst_ni,
    input  logic              port_busy_i,  // port B taken by NVDLA writes this cycle
    output logic              mem_en_o,
    output logic              mem_we_o,
    output logic [       7:0] mem_be_o,
    output logic [MEM_AW-1:0] mem_addr_o,
    output logic [      63:0] mem_wdata_o,
    input  logic [      63:0] mem_rdata_i
);

  // ------------------------------------------------------------------ sys
  logic        busy_q;
  logic        req_tgl_q;
  logic        we_q;
  logic [ 3:0] be_q;
  logic [31:0] addr_q;
  logic [31:0] wdata_q;
  (* ASYNC_REG = "TRUE" *) logic [SYNC_STAGES-1:0] ack_sync;
  logic        ack_seen_q;

  assign obi_gnt_o = obi_req_i && !busy_q;

  wire ack_edge = ack_sync[SYNC_STAGES-1] != ack_seen_q;

  always_ff @(posedge sys_clk_i or negedge sys_rst_ni) begin
    if (!sys_rst_ni) begin
      busy_q     <= 1'b0;
      req_tgl_q  <= 1'b0;
      we_q       <= 1'b0;
      be_q       <= '0;
      addr_q     <= '0;
      wdata_q    <= '0;
      ack_sync   <= '0;
      ack_seen_q <= 1'b0;
    end else begin
      ack_sync <= {ack_sync[SYNC_STAGES-2:0], dla_ack_tgl_q};
      if (obi_gnt_o) begin
        busy_q    <= 1'b1;
        req_tgl_q <= ~req_tgl_q;
        we_q      <= obi_we_i;
        be_q      <= obi_be_i;
        addr_q    <= obi_addr_i;
        wdata_q   <= obi_wdata_i;
      end else if (ack_edge) begin
        busy_q <= 1'b0;
      end
      if (ack_edge) ack_seen_q <= ~ack_seen_q;
    end
  end

  assign obi_rvalid_o = ack_edge;
  assign obi_rdata_o  = addr_q[2] ? dla_rdata_q[63:32] : dla_rdata_q[31:0];

  // ------------------------------------------------------------------ dla
  (* ASYNC_REG = "TRUE" *) logic [SYNC_STAGES-1:0] req_sync;
  logic req_seen_q;
  logic pending_q;  // request waiting for port B
  logic [MEM_RD_LAT-1:0] issued_q;  // access in flight inside dla_mem
  logic dla_ack_tgl_q;
  logic [63:0] dla_rdata_q;

  wire req_edge = req_sync[SYNC_STAGES-1] != req_seen_q;
  wire issue = (pending_q || req_edge) && !port_busy_i;

  always_ff @(posedge dla_clk_i or negedge dla_rst_ni) begin
    if (!dla_rst_ni) begin
      req_sync      <= '0;
      req_seen_q    <= 1'b0;
      pending_q     <= 1'b0;
      issued_q      <= '0;
      dla_ack_tgl_q <= 1'b0;
      dla_rdata_q   <= '0;
    end else begin
      req_sync <= {req_sync[SYNC_STAGES-2:0], req_tgl_q};
      if (req_edge) req_seen_q <= ~req_seen_q;
      if (issue) pending_q <= 1'b0;
      else if (req_edge) pending_q <= 1'b1;
      issued_q <= MEM_RD_LAT'({issued_q, issue});  // shift register
      if (issued_q[MEM_RD_LAT-1]) begin
        dla_rdata_q   <= mem_rdata_i;
        dla_ack_tgl_q <= ~dla_ack_tgl_q;
      end
    end
  end

  assign mem_en_o    = issue;
  assign mem_we_o    = we_q;
  assign mem_be_o    = addr_q[2] ? {be_q, 4'b0} : {4'b0, be_q};
  assign mem_addr_o  = addr_q[MEM_AW+2:3];
  assign mem_wdata_o = {wdata_q, wdata_q};

endmodule
