// Copyright 2022 EPFL
// Copyright 2026 edge_npu_fpga contributors
// Solderpad Hardware License, Version 2.1, see licenses/SHL-2.1.txt for details.
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
//
// ZCU104 top level: X-HEEP (cv32e40p) + NVDLA nv_small.
//
// Derived from hw/fpga/xilinx_core_v_mini_mcu_wrapper.sv of X-HEEP (https://github.com/x-heep/x-heep).
// Changed: reduced to the ZCU104, a second clock for NVDLA, nvdla_xheep_glue connected to the external ports.
// Port names are identical to the original
// (FPGA_ZCU104, no PS, NO_DDR_CLK_PORTS) so X-HEEP's pin_assign.xdc is reused as is:
// UART / JTAG / boot_select / LEDs / flash / GPIO are on the same board pins.
//
// Clocks (one MMCM, 300 MHz differential board clock):
//   clk_sys = 1200 MHz / SYS_DIV  (default 15 MHz, X-HEEP + NVDLA CSB, same as stock X-HEEP)
//   clk_dla = 1200 MHz / DLA_DIV  (default 100 MHz, NVDLA core + 2 MiB URAM tensor memory)
module xilinx_xheep_nvdla_wrapper
  import xheep_obi_pkg::*;
  import xheep_reg_pkg::*;
#(
    parameter int unsigned SYS_DIV = 80,  // 15 MHz
    parameter int unsigned DLA_DIV = 12,  // 100 MHz
    parameter int unsigned CLK_LED_COUNT_LENGTH = 27
) (
    inout logic clk_300mhz_n,
    inout logic clk_300mhz_p,

    inout  logic rst_i,
    output logic rst_led_o,
    output logic clk_led_o,

    inout logic boot_select_i,

    inout logic jtag_tck_i,
    inout logic jtag_tms_i,
    inout logic jtag_trst_ni,
    inout logic jtag_tdi_i,
    inout logic jtag_tdo_o,

    inout logic uart_rx_i,
    inout logic uart_tx_o,

    inout logic [12:0] gpio_io,

    output logic exit_value_o,
    inout  logic exit_valid_o,

    inout logic [3:0] spi_flash_sd_io,
    inout logic       spi_flash_csb_o,
    inout logic       spi_flash_sck_o,

    inout logic [3:0] spi_sd_io,
    inout logic       spi_csb_o,
    inout logic       spi_sck_o,

    inout logic spi_slave_sck_io,
    inout logic spi_slave_cs_io,
    inout logic spi_slave_mosi_io,
    inout logic spi_slave_miso_io,

    inout logic [3:0] spi2_sd_io,
    inout logic [1:0] spi2_csb_o,
    inout logic       spi2_sck_o,

    inout logic i2c_scl_io,
    inout logic i2c_sda_io,

    inout logic pdm2pcm_clk_io,
    inout logic pdm2pcm_pdm_io,

    inout logic i2s_sck_io,
    inout logic i2s_ws_io,
    inout logic i2s_sd_rx_io,
    inout logic i2s_sd_tx_io
);

  // ------------------------------------------------------------------ clocks
  logic clk_300, clk_fb, clk_sys_mmcm, clk_dla_mmcm, clk_sys, clk_dla, mmcm_locked;

  IBUFDS i_ibufds (
      .I (clk_300mhz_p),
      .IB(clk_300mhz_n),
      .O (clk_300)
  );

  MMCME4_BASE #(
      .CLKIN1_PERIOD   (3.333),
      .DIVCLK_DIVIDE   (1),
      .CLKFBOUT_MULT_F (4.0),            // VCO = 1200 MHz
      .CLKOUT0_DIVIDE_F(real'(SYS_DIV)),
      .CLKOUT1_DIVIDE  (DLA_DIV)
  ) i_mmcm (
      .CLKIN1   (clk_300),
      .CLKFBIN  (clk_fb),
      .CLKFBOUT (clk_fb),
      .CLKFBOUTB(),
      .CLKOUT0  (clk_sys_mmcm),
      .CLKOUT0B (),
      .CLKOUT1  (clk_dla_mmcm),
      .CLKOUT1B (),
      .CLKOUT2  (),
      .CLKOUT2B (),
      .CLKOUT3  (),
      .CLKOUT3B (),
      .CLKOUT4  (),
      .CLKOUT5  (),
      .CLKOUT6  (),
      .LOCKED   (mmcm_locked),
      .PWRDWN   (1'b0),
      .RST      (1'b0)
  );

  BUFG i_bufg_sys (
      .I(clk_sys_mmcm),
      .O(clk_sys)
  );
  BUFG i_bufg_dla (
      .I(clk_dla_mmcm),
      .O(clk_dla)
  );

  // ------------------------------------------------------------------ reset
  // ZCU104 CPU_RESET push button is active high; hold everything in reset until the MMCM locks.
  wire rst_n = !rst_i && mmcm_locked;
  assign rst_led_o = ~rst_n;

  logic [CLK_LED_COUNT_LENGTH-1:0] clk_count;
  always_ff @(posedge clk_sys or negedge rst_n) begin
    if (!rst_n) clk_count <= '0;
    else clk_count <= clk_count + 1'b1;
  end
  assign clk_led_o = clk_count[CLK_LED_COUNT_LENGTH-1];

  // ------------------------------------------------------------------ X-HEEP
  localparam int unsigned NDMA = core_v_mini_mcu_pkg::DMA_NUM_MASTER_PORTS;

  if_xif #() ext_if ();

  xheep_obi_req_t core_instr_req, core_data_req, debug_req;
  xheep_obi_rsp_t core_instr_rsp, core_data_rsp, debug_rsp;
  xheep_obi_req_t [NDMA-1:0] dma_rd_req, dma_wr_req, dma_ad_req;
  xheep_obi_rsp_t [NDMA-1:0] dma_rd_rsp, dma_wr_rsp, dma_ad_rsp;
  xheep_reg_req_t csb_req;
  xheep_reg_rsp_t csb_rsp;
  logic [31:0] exit_value;
  logic dla_irq, dla_dbb_err;

  wire ddr_rcv_clk = 1'b0;  // serial-link DDR clock pad: unused on ZCU104 (an inout, so via a wire)

  x_heep_system x_heep_system_i (
      .hart_id_i          ('0),
      .xheep_instance_id_i('0),
      .intr_vector_ext_i  ('0),
      .intr_ext_peripheral_i(dla_irq),
      .xif_compressed_if  (ext_if),
      .xif_issue_if       (ext_if),
      .xif_commit_if      (ext_if),
      .xif_mem_if         (ext_if),
      .xif_mem_result_if  (ext_if),
      .xif_result_if      (ext_if),

      .ext_xbar_master_req_i ('0),
      .ext_xbar_master_resp_o(),
      .ext_core_instr_req_o  (core_instr_req),
      .ext_core_instr_resp_i (core_instr_rsp),
      .ext_core_data_req_o   (core_data_req),
      .ext_core_data_resp_i  (core_data_rsp),
      .ext_debug_master_req_o(debug_req),
      .ext_debug_master_resp_i(debug_rsp),
      .ext_dma_read_req_o    (dma_rd_req),
      .ext_dma_read_resp_i   (dma_rd_rsp),
      .ext_dma_write_req_o   (dma_wr_req),
      .ext_dma_write_resp_i  (dma_wr_rsp),
      .ext_dma_addr_req_o    (dma_ad_req),
      .ext_dma_addr_resp_i   (dma_ad_rsp),
      .hw_fifo_req_o         (),
      .hw_fifo_resp_i        ('0),

      .ext_peripheral_slave_req_o (csb_req),
      .ext_peripheral_slave_resp_i(csb_rsp),
      .ext_ao_peripheral_req_i    ('0),
      .ext_ao_peripheral_resp_o   (),

      .cpu_subsystem_powergate_switch_no           (),
      .cpu_subsystem_powergate_switch_ack_ni       ('0),
      .peripheral_subsystem_powergate_switch_no    (),
      .peripheral_subsystem_powergate_switch_ack_ni('0),
      .external_subsystem_powergate_switch_no      (),
      .external_subsystem_powergate_switch_ack_ni  ('0),
      .external_subsystem_powergate_iso_no         (),
      .external_subsystem_rst_no                   (),
      .external_ram_banks_set_retentive_no         (),
      .external_subsystem_clkgate_en_no            (),
      .exit_value_o                                (exit_value),

      .ext_dma_slot_tx_i('0),
      .ext_dma_slot_rx_i('0),
      .ext_dma_stop_i   ('0),
      .hw_fifo_done_i   ('0),
      .dma_done_o       (),

      .clk_i            (clk_sys),
      .rst_ni           (rst_n),
      .boot_select_i    (boot_select_i),
      .jtag_tck_i       (jtag_tck_i),
      .jtag_tms_i       (jtag_tms_i),
      .jtag_trst_ni     (jtag_trst_ni),
      .jtag_tdi_i       (jtag_tdi_i),
      .jtag_tdo_o       (jtag_tdo_o),
      .uart_rx_i        (uart_rx_i),
      .uart_tx_o        (uart_tx_o),
      .exit_valid_o     (exit_valid_o),
      .ddr_rcv_clk_i    (ddr_rcv_clk),
      .ddr_snd_clk_o    (),
      .gpio_0_io        (gpio_io[0]),
      .gpio_1_io        (gpio_io[1]),
      .gpio_2_io        (gpio_io[2]),
      .gpio_3_io        (gpio_io[3]),
      .gpio_4_io        (gpio_io[4]),
      .gpio_5_io        (gpio_io[5]),
      .gpio_6_io        (gpio_io[6]),
      .gpio_7_io        (gpio_io[7]),
      .gpio_8_io        (gpio_io[8]),
      .gpio_9_io        (gpio_io[9]),
      .gpio_10_io       (gpio_io[10]),
      .gpio_11_io       (gpio_io[11]),
      .gpio_12_io       (gpio_io[12]),
      .spi_flash_sck_io (spi_flash_sck_o),
      .spi_flash_cs_0_io(spi_flash_csb_o),
      .spi_flash_cs_1_io(),
      .spi_flash_sd_0_io(spi_flash_sd_io[0]),
      .spi_flash_sd_1_io(spi_flash_sd_io[1]),
      .spi_flash_sd_2_io(spi_flash_sd_io[2]),
      .spi_flash_sd_3_io(spi_flash_sd_io[3]),
      .spi_sck_io       (spi_sck_o),
      .spi_cs_0_io      (spi_csb_o),
      .spi_cs_1_io      (),
      .spi_sd_0_io      (spi_sd_io[0]),
      .spi_sd_1_io      (spi_sd_io[1]),
      .spi_sd_2_io      (spi_sd_io[2]),
      .spi_sd_3_io      (spi_sd_io[3]),
      .spi_slave_sck_io (spi_slave_sck_io),
      .spi_slave_cs_io  (spi_slave_cs_io),
      .spi_slave_miso_io(spi_slave_miso_io),
      .spi_slave_mosi_io(spi_slave_mosi_io),
      .pdm2pcm_pdm_io   (pdm2pcm_pdm_io),
      .pdm2pcm_clk_io   (pdm2pcm_clk_io),
      .i2s_sck_io       (i2s_sck_io),
      .i2s_ws_io        (i2s_ws_io),
      .i2s_sd_rx_io     (i2s_sd_rx_io),
      .i2s_sd_tx_io     (i2s_sd_tx_io),
      .spi2_cs_0_io     (spi2_csb_o[0]),
      .spi2_cs_1_io     (spi2_csb_o[1]),
      .spi2_sck_io      (spi2_sck_o),
      .spi2_sd_0_io     (spi2_sd_io[0]),
      .spi2_sd_1_io     (spi2_sd_io[1]),
      .spi2_sd_2_io     (spi2_sd_io[2]),
      .spi2_sd_3_io     (spi2_sd_io[3]),
      .i2c_scl_io       (i2c_scl_io),
      .i2c_sda_io       (i2c_sda_io)
  );

  assign exit_value_o = exit_value[0];

  // ------------------------------------------------------------------ NVDLA
  nvdla_xheep_glue #(
      .NDMA         (NDMA),
      .MEM_BYTES    (2 * 1024 * 1024),
      .MEM_RAM_STYLE("ultra")
  ) i_nvdla (
      .clk_i              (clk_sys),
      .rst_ni             (rst_n),
      .dla_clk_i          (clk_dla),
      .core_instr_req_i   (core_instr_req),
      .core_instr_resp_o  (core_instr_rsp),
      .core_data_req_i    (core_data_req),
      .core_data_resp_o   (core_data_rsp),
      .debug_master_req_i (debug_req),
      .debug_master_resp_o(debug_rsp),
      .dma_read_req_i     (dma_rd_req),
      .dma_read_resp_o    (dma_rd_rsp),
      .dma_write_req_i    (dma_wr_req),
      .dma_write_resp_o   (dma_wr_rsp),
      .dma_addr_req_i     (dma_ad_req),
      .dma_addr_resp_o    (dma_ad_rsp),
      .csb_req_i          (csb_req),
      .csb_resp_o         (csb_rsp),
      .irq_o              (dla_irq),
      .dbb_err_o          (dla_dbb_err)
  );

  // All four PL LEDs are taken by X-HEEP's pin_assign.xdc; dla_dbb_err (DBB access outside the
  // tensor memory) is kept for ILA probing. Mark it so synthesis does not trim it.
  (* mark_debug = "true" *) logic dla_dbb_err_dbg;
  assign dla_dbb_err_dbg = dla_dbb_err;

endmodule
