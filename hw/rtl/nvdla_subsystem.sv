// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// nvdla_subsystem: NVDLA nv_small + its private tensor memory.
//
//                  sys_clk (X-HEEP)                 dla_clk (NVDLA core)
//   reg_*  ------> nvdla_reg2csb --CSB--> NV_nvdla (csb clk = sys_clk)
//                                           |  DBB (AXI subset, 64b)
//                                           v
//   obi_*  ------> dla_obi_cdc_port ----> nvdla_dbb_slave --> dla_mem (2 MiB)
//                  (toggle CDC)            port A: DBB read
//                                          port B: DBB write > CPU
//   irq_o  <------ dla_intr (already synchronised to the CSB clock by NVDLA)
//
// Ports are flat (no X-HEEP structs) so this block can be verilated alone
// (hw/tb/nvdla_ss) as well as instantiated by xheep_nvdla_top.
module nvdla_subsystem #(
    parameter int unsigned MEM_BYTES     = 2 * 1024 * 1024,
    parameter              MEM_RAM_STYLE = "ultra",
    parameter int unsigned MEM_RD_LAT    = 3,        // tensor memory read latency (URAM pipeline)
    parameter bit          DBB_RANDOM_STALL = 1'b0,  // verification only
    localparam int unsigned MEM_WORDS    = MEM_BYTES / 8,
    localparam int unsigned MEM_AW       = $clog2(MEM_WORDS)
) (
    input logic sys_clk_i,
    input logic sys_rst_ni,
    input logic dla_clk_i,
    input logic dla_rst_ni,  // synchronous to dla_clk_i (see dla_rstgen)

    // CSB register window (X-HEEP ext peripheral, reg_intf)
    input  logic        reg_valid_i,
    input  logic        reg_write_i,
    input  logic [31:0] reg_addr_i,
    input  logic [31:0] reg_wdata_i,
    output logic        reg_ready_o,
    output logic [31:0] reg_rdata_o,
    output logic        reg_error_o,

    // tensor memory window (X-HEEP ext slave, OBI)
    input  logic        obi_req_i,
    input  logic        obi_we_i,
    input  logic [ 3:0] obi_be_i,
    input  logic [31:0] obi_addr_i,
    input  logic [31:0] obi_wdata_i,
    output logic        obi_gnt_o,
    output logic        obi_rvalid_o,
    output logic [31:0] obi_rdata_o,

    output logic irq_o,
    output logic dbb_err_o
);

  // ----------------------------------------------------------------- CSB
  logic        csb2nvdla_valid, csb2nvdla_ready, csb2nvdla_write, csb2nvdla_nposted;
  logic [15:0] csb2nvdla_addr;
  logic [31:0] csb2nvdla_wdat;
  logic        nvdla2csb_valid, nvdla2csb_wr_complete;
  logic [31:0] nvdla2csb_data;

  nvdla_reg2csb i_reg2csb (
      .clk_i                  (sys_clk_i),
      .rst_ni                 (sys_rst_ni),
      .reg_valid_i,
      .reg_write_i,
      .reg_addr_i,
      .reg_wdata_i,
      .reg_ready_o,
      .reg_rdata_o,
      .reg_error_o,
      .csb2nvdla_valid_o      (csb2nvdla_valid),
      .csb2nvdla_ready_i      (csb2nvdla_ready),
      .csb2nvdla_addr_o       (csb2nvdla_addr),
      .csb2nvdla_wdat_o       (csb2nvdla_wdat),
      .csb2nvdla_write_o      (csb2nvdla_write),
      .csb2nvdla_nposted_o    (csb2nvdla_nposted),
      .nvdla2csb_valid_i      (nvdla2csb_valid),
      .nvdla2csb_data_i       (nvdla2csb_data),
      .nvdla2csb_wr_complete_i(nvdla2csb_wr_complete)
  );

  // ----------------------------------------------------------------- DBB
  logic aw_valid, aw_ready, w_valid, w_ready, w_last, b_valid, b_ready;
  logic ar_valid, ar_ready, r_valid, r_ready, r_last;
  logic [7:0] aw_id, b_id, ar_id, r_id, w_strb;
  logic [3:0] aw_len, ar_len;
  logic [31:0] aw_addr, ar_addr;
  logic [63:0] w_data, r_data;

  NV_nvdla i_nvdla (
      .dla_core_clk                 (dla_clk_i),
      .dla_csb_clk                  (sys_clk_i),
      .global_clk_ovr_on            (1'b0),
      .tmc2slcg_disable_clock_gating(1'b0),
      .dla_reset_rstn               (dla_rst_ni),
      .direct_reset_                (dla_rst_ni),
      .test_mode                    (1'b0),
      .csb2nvdla_valid              (csb2nvdla_valid),
      .csb2nvdla_ready              (csb2nvdla_ready),
      .csb2nvdla_addr               (csb2nvdla_addr),
      .csb2nvdla_wdat               (csb2nvdla_wdat),
      .csb2nvdla_write              (csb2nvdla_write),
      .csb2nvdla_nposted            (csb2nvdla_nposted),
      .nvdla2csb_valid              (nvdla2csb_valid),
      .nvdla2csb_data               (nvdla2csb_data),
      .nvdla2csb_wr_complete        (nvdla2csb_wr_complete),
      .nvdla_core2dbb_aw_awvalid    (aw_valid),
      .nvdla_core2dbb_aw_awready    (aw_ready),
      .nvdla_core2dbb_aw_awid       (aw_id),
      .nvdla_core2dbb_aw_awlen      (aw_len),
      .nvdla_core2dbb_aw_awaddr     (aw_addr),
      .nvdla_core2dbb_w_wvalid      (w_valid),
      .nvdla_core2dbb_w_wready      (w_ready),
      .nvdla_core2dbb_w_wdata       (w_data),
      .nvdla_core2dbb_w_wstrb       (w_strb),
      .nvdla_core2dbb_w_wlast       (w_last),
      .nvdla_core2dbb_b_bvalid      (b_valid),
      .nvdla_core2dbb_b_bready      (b_ready),
      .nvdla_core2dbb_b_bid         (b_id),
      .nvdla_core2dbb_ar_arvalid    (ar_valid),
      .nvdla_core2dbb_ar_arready    (ar_ready),
      .nvdla_core2dbb_ar_arid       (ar_id),
      .nvdla_core2dbb_ar_arlen      (ar_len),
      .nvdla_core2dbb_ar_araddr     (ar_addr),
      .nvdla_core2dbb_r_rvalid      (r_valid),
      .nvdla_core2dbb_r_rready      (r_ready),
      .nvdla_core2dbb_r_rid         (r_id),
      .nvdla_core2dbb_r_rlast       (r_last),
      .nvdla_core2dbb_r_rdata       (r_data),
      .dla_intr                     (irq_o),
      .nvdla_pwrbus_ram_c_pd        (32'b0),
      .nvdla_pwrbus_ram_ma_pd       (32'b0),
      .nvdla_pwrbus_ram_mb_pd       (32'b0),
      .nvdla_pwrbus_ram_p_pd        (32'b0),
      .nvdla_pwrbus_ram_o_pd        (32'b0),
      .nvdla_pwrbus_ram_a_pd        (32'b0)
  );

  // ----------------------------------------------------------------- memory
  logic              a_en;
  logic [MEM_AW-1:0] a_addr;
  logic [      63:0] a_rdata;
  logic              dbb_b_en, dbb_b_busy;
  logic [MEM_AW-1:0] dbb_b_addr;
  logic [      63:0] dbb_b_wdata;
  logic [       7:0] dbb_b_be;
  logic              cpu_en, cpu_we;
  logic [MEM_AW-1:0] cpu_addr;
  logic [      63:0] cpu_wdata;
  logic [       7:0] cpu_be;
  logic [      63:0] b_rdata;

  nvdla_dbb_slave #(
      .MEM_AW      (MEM_AW),
      .MEM_RD_LAT  (MEM_RD_LAT),
      .RANDOM_STALL(DBB_RANDOM_STALL)
  ) i_dbb (
      .clk_i        (dla_clk_i),
      .rst_ni       (dla_rst_ni),
      .aw_valid_i   (aw_valid),
      .aw_ready_o   (aw_ready),
      .aw_id_i      (aw_id),
      .aw_len_i     (aw_len),
      .aw_addr_i    (aw_addr),
      .w_valid_i    (w_valid),
      .w_ready_o    (w_ready),
      .w_data_i     (w_data),
      .w_strb_i     (w_strb),
      .w_last_i     (w_last),
      .b_valid_o    (b_valid),
      .b_ready_i    (b_ready),
      .b_id_o       (b_id),
      .ar_valid_i   (ar_valid),
      .ar_ready_o   (ar_ready),
      .ar_id_i      (ar_id),
      .ar_len_i     (ar_len),
      .ar_addr_i    (ar_addr),
      .r_valid_o    (r_valid),
      .r_ready_i    (r_ready),
      .r_id_o       (r_id),
      .r_last_o     (r_last),
      .r_data_o     (r_data),
      .mem_a_en_o   (a_en),
      .mem_a_addr_o (a_addr),
      .mem_a_rdata_i(a_rdata),
      .mem_b_en_o   (dbb_b_en),
      .mem_b_addr_o (dbb_b_addr),
      .mem_b_wdata_o(dbb_b_wdata),
      .mem_b_be_o   (dbb_b_be),
      .mem_b_busy_o (dbb_b_busy),
      .err_o        (dbb_err_o)
  );

  dla_obi_cdc_port #(
      .MEM_AW    (MEM_AW),
      .MEM_RD_LAT(MEM_RD_LAT)
  ) i_cpu_port (
      .sys_clk_i,
      .sys_rst_ni,
      .obi_req_i,
      .obi_we_i,
      .obi_be_i,
      .obi_addr_i,
      .obi_wdata_i,
      .obi_gnt_o,
      .obi_rvalid_o,
      .obi_rdata_o,
      .dla_clk_i,
      .dla_rst_ni,
      .port_busy_i(dbb_b_busy),
      .mem_en_o   (cpu_en),
      .mem_we_o   (cpu_we),
      .mem_be_o   (cpu_be),
      .mem_addr_o (cpu_addr),
      .mem_wdata_o(cpu_wdata),
      .mem_rdata_i(b_rdata)
  );

  dla_mem #(
      .DEPTH    (MEM_WORDS),
      .RAM_STYLE(MEM_RAM_STYLE),
      .RD_LAT   (MEM_RD_LAT)
  ) i_mem (
      .clk_i    (dla_clk_i),
      .a_en_i   (a_en),
      .a_addr_i (a_addr),
      .a_rdata_o(a_rdata),
      .b_en_i   (dbb_b_en || cpu_en),
      .b_we_i   (dbb_b_en || cpu_we),
      .b_be_i   (dbb_b_en ? dbb_b_be : cpu_be),
      .b_addr_i (dbb_b_en ? dbb_b_addr : cpu_addr),
      .b_wdata_i(dbb_b_en ? dbb_b_wdata : cpu_wdata),
      .b_rdata_o(b_rdata)
  );

endmodule
