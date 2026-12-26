// Copyright 2022 EPFL
// Copyright 2026 edge_npu_fpga contributors
// Solderpad Hardware License, Version 2.1, see licenses/SHL-2.1.txt for details.
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
//
// The x_heep_system instance is derived from hw/fpga/xilinx_core_v_mini_mcu_wrapper.sv of X-HEEP
// (https://github.com/x-heep/x-heep).
//
// Full-SoC simulation top: x_heep_system (cv32e40p) + nvdla_xheep_glue (NVDLA nv_small),
// wired exactly as in hw/fpga/zcu104/xilinx_xheep_nvdla_wrapper.sv, with the board replaced
// by the C++ testbench (tb_xheep_nvdla.cpp): two clocks, reset, program preload through
// DPI (like X-HEEP's own testbench), UART through lowRISC's uartdpi.
module tb_xheep_nvdla
  import xheep_obi_pkg::*;
  import xheep_reg_pkg::*;
#(
    parameter int unsigned CLK_FREQUENCY_KHZ = 100_000  // must match TARGET=sim (UART timing)
) (
    input  logic        clk_i,
    input  logic        dla_clk_i,
    input  logic        rst_ni,
    output logic        exit_valid_o,
    output logic [31:0] exit_value_o,
    output logic        dla_irq_o,
    output logic        dla_dbb_err_o
);
  localparam int unsigned NDMA = core_v_mini_mcu_pkg::DMA_NUM_MASTER_PORTS;

  // x_heep_system's clock/reset are inout pads: feed them through wires (as X-HEEP's testharness)
  wire clk = clk_i, rst_n = rst_ni;
  wire ddr_rcv_clk = 1'b0;
  wire uart_rx, uart_tx, exit_valid;
  wire boot_select = 1'b0;  // "JTAG" boot: the bootrom waits for the exit-loop flag
  wire jtag_tck = 1'b0, jtag_tms = 1'b0, jtag_trst_n = 1'b0, jtag_tdi = 1'b0;
  wire jtag_tdo;
  wire [12:0] gpio;
  wire [3:0] spi_flash_sd, spi_sd, spi2_sd;
  wire spi_flash_cs, spi_flash_sck, spi_cs, spi_sck, spi2_cs0, spi2_cs1, spi2_sck;
  wire spi_slave_sck = 1'b0, spi_slave_cs = 1'b1, spi_slave_mosi = 1'b0;
  wire spi_slave_miso, i2c_scl, i2c_sda, pdm_clk, pdm_pdm, i2s_sck, i2s_ws, i2s_rx, i2s_tx;

  if_xif #() ext_if ();

  xheep_obi_req_t core_instr_req, core_data_req, debug_req;
  xheep_obi_rsp_t core_instr_rsp, core_data_rsp, debug_rsp;
  xheep_obi_req_t [NDMA-1:0] dma_rd_req, dma_wr_req, dma_ad_req;
  xheep_obi_rsp_t [NDMA-1:0] dma_rd_rsp, dma_wr_rsp, dma_ad_rsp;
  xheep_reg_req_t csb_req;
  xheep_reg_rsp_t csb_rsp;

  x_heep_system x_heep_system_i (
      .hart_id_i            ('0),
      .xheep_instance_id_i  ('0),
      .intr_vector_ext_i    ('0),
      .intr_ext_peripheral_i(dla_irq_o),
      .xif_compressed_if    (ext_if),
      .xif_issue_if         (ext_if),
      .xif_commit_if        (ext_if),
      .xif_mem_if           (ext_if),
      .xif_mem_result_if    (ext_if),
      .xif_result_if        (ext_if),

      .ext_xbar_master_req_i  ('0),
      .ext_xbar_master_resp_o (),
      .ext_core_instr_req_o   (core_instr_req),
      .ext_core_instr_resp_i  (core_instr_rsp),
      .ext_core_data_req_o    (core_data_req),
      .ext_core_data_resp_i   (core_data_rsp),
      .ext_debug_master_req_o (debug_req),
      .ext_debug_master_resp_i(debug_rsp),
      .ext_dma_read_req_o     (dma_rd_req),
      .ext_dma_read_resp_i    (dma_rd_rsp),
      .ext_dma_write_req_o    (dma_wr_req),
      .ext_dma_write_resp_i   (dma_wr_rsp),
      .ext_dma_addr_req_o     (dma_ad_req),
      .ext_dma_addr_resp_i    (dma_ad_rsp),
      .hw_fifo_req_o          (),
      .hw_fifo_resp_i         ('0),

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
      .exit_value_o                                (exit_value_o),

      .ext_dma_slot_tx_i('0),
      .ext_dma_slot_rx_i('0),
      .ext_dma_stop_i   ('0),
      .hw_fifo_done_i   ('0),
      .dma_done_o       (),

      .clk_i            (clk),
      .rst_ni           (rst_n),
      .boot_select_i    (boot_select),
      .jtag_tck_i       (jtag_tck),
      .jtag_tms_i       (jtag_tms),
      .jtag_trst_ni     (jtag_trst_n),
      .jtag_tdi_i       (jtag_tdi),
      .jtag_tdo_o       (jtag_tdo),
      .uart_rx_i        (uart_rx),
      .uart_tx_o        (uart_tx),
      .exit_valid_o     (exit_valid),
      .ddr_rcv_clk_i    (ddr_rcv_clk),
      .ddr_snd_clk_o    (),
      .gpio_0_io        (gpio[0]),
      .gpio_1_io        (gpio[1]),
      .gpio_2_io        (gpio[2]),
      .gpio_3_io        (gpio[3]),
      .gpio_4_io        (gpio[4]),
      .gpio_5_io        (gpio[5]),
      .gpio_6_io        (gpio[6]),
      .gpio_7_io        (gpio[7]),
      .gpio_8_io        (gpio[8]),
      .gpio_9_io        (gpio[9]),
      .gpio_10_io       (gpio[10]),
      .gpio_11_io       (gpio[11]),
      .gpio_12_io       (gpio[12]),
      .spi_flash_sck_io (spi_flash_sck),
      .spi_flash_cs_0_io(spi_flash_cs),
      .spi_flash_cs_1_io(),
      .spi_flash_sd_0_io(spi_flash_sd[0]),
      .spi_flash_sd_1_io(spi_flash_sd[1]),
      .spi_flash_sd_2_io(spi_flash_sd[2]),
      .spi_flash_sd_3_io(spi_flash_sd[3]),
      .spi_sck_io       (spi_sck),
      .spi_cs_0_io      (spi_cs),
      .spi_cs_1_io      (),
      .spi_sd_0_io      (spi_sd[0]),
      .spi_sd_1_io      (spi_sd[1]),
      .spi_sd_2_io      (spi_sd[2]),
      .spi_sd_3_io      (spi_sd[3]),
      .spi_slave_sck_io (spi_slave_sck),
      .spi_slave_cs_io  (spi_slave_cs),
      .spi_slave_miso_io(spi_slave_miso),
      .spi_slave_mosi_io(spi_slave_mosi),
      .pdm2pcm_pdm_io   (pdm_pdm),
      .pdm2pcm_clk_io   (pdm_clk),
      .i2s_sck_io       (i2s_sck),
      .i2s_ws_io        (i2s_ws),
      .i2s_sd_rx_io     (i2s_rx),
      .i2s_sd_tx_io     (i2s_tx),
      .spi2_cs_0_io     (spi2_cs0),
      .spi2_cs_1_io     (spi2_cs1),
      .spi2_sck_io      (spi2_sck),
      .spi2_sd_0_io     (spi2_sd[0]),
      .spi2_sd_1_io     (spi2_sd[1]),
      .spi2_sd_2_io     (spi2_sd[2]),
      .spi2_sd_3_io     (spi2_sd[3]),
      .i2c_scl_io       (i2c_scl),
      .i2c_sda_io       (i2c_sda)
  );

  assign exit_valid_o = exit_valid;

  nvdla_xheep_glue #(
      .NDMA         (NDMA),
      .MEM_BYTES    (2 * 1024 * 1024),
      .MEM_RAM_STYLE("block")
  ) i_nvdla (
      .clk_i              (clk_i),
      .rst_ni             (rst_ni),
      .dla_clk_i          (dla_clk_i),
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
      .irq_o              (dla_irq_o),
      .dbb_err_o          (dla_dbb_err_o)
  );

  uartdpi #(
      .BAUD(CLK_FREQUENCY_KHZ * 1000 / 20),
      .FREQ(CLK_FREQUENCY_KHZ * 1000),
      .NAME("uart0")
  ) i_uart0 (
      .clk_i (clk_i),
      .rst_ni(rst_ni),
      .tx_o  (uart_rx),
      .rx_i  (uart_tx)
  );

  // ------------------------------------------------------------------ preload (DPI)
  // Same back-door X-HEEP's testbench uses: 8 contiguous 32 KiB banks of 8192 words.
  export "DPI-C" task tb_sram_write;
  export "DPI-C" task tb_set_exit_loop;

  task automatic tb_sram_write(input int unsigned byte_addr, input int unsigned data);
    int unsigned w;
    w = (byte_addr >> 2) % 8192;
    case (byte_addr >> 15)
      0: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram0_i.tc_ram_i.sram[w] = data;
      1: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram1_i.tc_ram_i.sram[w] = data;
      2: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram2_i.tc_ram_i.sram[w] = data;
      3: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram3_i.tc_ram_i.sram[w] = data;
      4: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram4_i.tc_ram_i.sram[w] = data;
      5: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram5_i.tc_ram_i.sram[w] = data;
      6: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram6_i.tc_ram_i.sram[w] = data;
      7: x_heep_system_i.core_v_mini_mcu_i.memory_subsystem_i.ram7_i.tc_ram_i.sram[w] = data;
      default: $display("[tb] SRAM preload address 0x%08x out of range", byte_addr);
    endcase
  endtask

  task automatic tb_set_exit_loop();
    x_heep_system_i.core_v_mini_mcu_i.ao_peripheral_subsystem_i.soc_ctrl_i.testbench_set_exit_loop[0] = 1'b1;
  endtask

endmodule
