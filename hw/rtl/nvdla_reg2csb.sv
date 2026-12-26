// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// nvdla_reg2csb: X-HEEP register interface (pulp reg_intf, valid/ready,
// response in the ready cycle) -> NVDLA configuration space bus (CSB).
//
// * The CSB clock of NVDLA (dla_csb_clk) is the X-HEEP system clock, NVDLA
//   crosses into its core clock internally.
// * CSB address = byte offset [17:2] (NVDLA register space = 256 KiB). The
//   X-HEEP window must be 256 KiB aligned (see configs/xheep_nvdla.py).
// * Writes are sent "posted" and acknowledged as soon as the CSB accepts them
//   (same behaviour as NVIDIA's NV_NVDLA_apb2csb). Ordering is preserved by
//   the CSB, so a following read observes the write.
// * Only 32-bit accesses are supported (wstrb is ignored), like the KMD does.
module nvdla_reg2csb (
    input logic clk_i,
    input logic rst_ni,

    // register interface (flattened xheep_reg_req_t / xheep_reg_rsp_t)
    input  logic        reg_valid_i,
    input  logic        reg_write_i,
    input  logic [31:0] reg_addr_i,
    input  logic [31:0] reg_wdata_i,
    output logic        reg_ready_o,
    output logic [31:0] reg_rdata_o,
    output logic        reg_error_o,

    // NVDLA CSB
    output logic        csb2nvdla_valid_o,
    input  logic        csb2nvdla_ready_i,
    output logic [15:0] csb2nvdla_addr_o,
    output logic [31:0] csb2nvdla_wdat_o,
    output logic        csb2nvdla_write_o,
    output logic        csb2nvdla_nposted_o,
    input  logic        nvdla2csb_valid_i,
    input  logic [31:0] nvdla2csb_data_i,
    input  logic        nvdla2csb_wr_complete_i
);

  // rd_pending: a read was accepted by the CSB, waiting for its data
  logic rd_pending;

  assign csb2nvdla_valid_o   = reg_valid_i && !rd_pending;
  assign csb2nvdla_addr_o    = reg_addr_i[17:2];
  assign csb2nvdla_wdat_o    = reg_wdata_i;
  assign csb2nvdla_write_o   = reg_write_i;
  assign csb2nvdla_nposted_o = 1'b0;

  wire csb_fire = csb2nvdla_valid_o && csb2nvdla_ready_i;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) rd_pending <= 1'b0;
    else if (rd_pending && nvdla2csb_valid_i) rd_pending <= 1'b0;
    else if (csb_fire && !reg_write_i) rd_pending <= 1'b1;
  end

  assign reg_ready_o = (csb_fire && reg_write_i) || (rd_pending && nvdla2csb_valid_i);
  assign reg_rdata_o = nvdla2csb_data_i;
  assign reg_error_o = 1'b0;

  logic unused;
  assign unused = nvdla2csb_wr_complete_i ^ (|reg_addr_i[1:0]);

endmodule
