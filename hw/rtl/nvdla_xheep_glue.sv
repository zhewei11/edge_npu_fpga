// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// nvdla_xheep_glue: attaches nvdla_subsystem to the external ports of x_heep_system.
//
//   x_heep_system                                   nvdla_xheep_glue
//   ext_core_instr/data, ext_debug_master,  ──OBI──► xbar_varlat_n_to_one ─► tensor memory
//   ext_dma_{read,write,addr}[*]                     (0xC0000000, 2 MiB, mirrored in 1 GiB)
//   ext_peripheral_slave (reg_intf)         ──REG──► NVDLA CSB (0x200C0000, 256 KiB)
//   intr_ext_peripheral_i (FIC bit 15)      ◄──────  NVDLA interrupt
//
// Board independent: used by the ZCU104 wrapper and by simulation harnesses.
module nvdla_xheep_glue #(
    parameter int unsigned NDMA          = 2,
    parameter int unsigned MEM_BYTES     = 2 * 1024 * 1024,
    parameter              MEM_RAM_STYLE = "ultra",
    parameter type         obi_req_t     = xheep_obi_pkg::xheep_obi_req_t,
    parameter type         obi_rsp_t     = xheep_obi_pkg::xheep_obi_rsp_t,
    parameter type         reg_req_t     = xheep_reg_pkg::xheep_reg_req_t,
    parameter type         reg_rsp_t     = xheep_reg_pkg::xheep_reg_rsp_t
) (
    input logic clk_i,      // X-HEEP clock (also NVDLA CSB clock)
    input logic rst_ni,     // asynchronous, active low (board reset)
    input logic dla_clk_i,  // NVDLA core + tensor memory clock

    input  obi_req_t            core_instr_req_i,
    output obi_rsp_t            core_instr_resp_o,
    input  obi_req_t            core_data_req_i,
    output obi_rsp_t            core_data_resp_o,
    input  obi_req_t            debug_master_req_i,
    output obi_rsp_t            debug_master_resp_o,
    input  obi_req_t [NDMA-1:0] dma_read_req_i,
    output obi_rsp_t [NDMA-1:0] dma_read_resp_o,
    input  obi_req_t [NDMA-1:0] dma_write_req_i,
    output obi_rsp_t [NDMA-1:0] dma_write_resp_o,
    input  obi_req_t [NDMA-1:0] dma_addr_req_i,
    output obi_rsp_t [NDMA-1:0] dma_addr_resp_o,

    input  reg_req_t csb_req_i,
    output reg_rsp_t csb_resp_o,

    output logic irq_o,
    output logic dbb_err_o
);

  // ---------------------------------------------------------------- resets
  logic sys_rst_n, dla_rst_n;
  dla_rstgen i_sys_rstgen (
      .clk_i (clk_i),
      .rst_ni(rst_ni),
      .rst_no(sys_rst_n)
  );
  dla_rstgen i_dla_rstgen (
      .clk_i (dla_clk_i),
      .rst_ni(rst_ni),
      .rst_no(dla_rst_n)
  );

  // ---------------------------------------------------------------- OBI N:1
  localparam int unsigned NM = 3 + 3 * NDMA;
  obi_req_t [NM-1:0] m_req;
  obi_rsp_t [NM-1:0] m_rsp;
  obi_req_t          s_req;
  obi_rsp_t          s_rsp;

  assign m_req[0] = core_data_req_i;
  assign m_req[1] = debug_master_req_i;
  assign m_req[2] = core_instr_req_i;
  assign core_data_resp_o = m_rsp[0];
  assign debug_master_resp_o = m_rsp[1];
  assign core_instr_resp_o = m_rsp[2];
  for (genvar i = 0; i < NDMA; i++) begin : g_dma
    assign m_req[3+3*i] = dma_read_req_i[i];
    assign m_req[4+3*i] = dma_write_req_i[i];
    assign m_req[5+3*i] = dma_addr_req_i[i];
    assign dma_read_resp_o[i] = m_rsp[3+3*i];
    assign dma_write_resp_o[i] = m_rsp[4+3*i];
    assign dma_addr_resp_o[i] = m_rsp[5+3*i];
  end

  xbar_varlat_n_to_one #(
      .XBAR_NMASTER(NM),
      .obi_req_t   (obi_req_t),
      .obi_rsp_t   (obi_rsp_t)
  ) i_xbar (
      .clk_i        (clk_i),
      .rst_ni       (sys_rst_n),
      .master_req_i (m_req),
      .master_resp_o(m_rsp),
      .slave_req_o  (s_req),
      .slave_resp_i (s_rsp)
  );

  // ---------------------------------------------------------------- NVDLA
  logic        reg_ready, reg_error;
  logic [31:0] reg_rdata;

  nvdla_subsystem #(
      .MEM_BYTES    (MEM_BYTES),
      .MEM_RAM_STYLE(MEM_RAM_STYLE)
  ) i_nvdla_ss (
      .sys_clk_i   (clk_i),
      .sys_rst_ni  (sys_rst_n),
      .dla_clk_i   (dla_clk_i),
      .dla_rst_ni  (dla_rst_n),
      .reg_valid_i (csb_req_i.valid),
      .reg_write_i (csb_req_i.write),
      .reg_addr_i  (csb_req_i.addr),
      .reg_wdata_i (csb_req_i.wdata),
      .reg_ready_o (reg_ready),
      .reg_rdata_o (reg_rdata),
      .reg_error_o (reg_error),
      .obi_req_i   (s_req.req),
      .obi_we_i    (s_req.we),
      .obi_be_i    (s_req.be),
      .obi_addr_i  (s_req.addr),
      .obi_wdata_i (s_req.wdata),
      .obi_gnt_o   (s_rsp.gnt),
      .obi_rvalid_o(s_rsp.rvalid),
      .obi_rdata_o (s_rsp.rdata),
      .irq_o       (irq_o),
      .dbb_err_o   (dbb_err_o)
  );

  assign csb_resp_o.ready = reg_ready;
  assign csb_resp_o.rdata = reg_rdata;
  assign csb_resp_o.error = reg_error;

endmodule
