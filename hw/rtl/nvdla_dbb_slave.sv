// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// nvdla_dbb_slave: NVDLA data-backbone (DBB) port -> dla_mem.
//
// The NVDLA DBB is an AXI4 subset (nv_small: 64-bit data, 32-bit address,
// 8-bit ID, 4-bit LEN, INCR bursts of full-width beats, no SIZE/BURST/RESP).
//   * reads  use dla_mem port A exclusively (1 beat / cycle sustained)
//   * writes use dla_mem port B; they have priority over the CPU port
//     (mem_b_busy_o tells the CPU-side arbiter that port B is taken)
// Responses are returned in order (legal for any ID).
module nvdla_dbb_slave #(
    parameter int unsigned MEM_AW = 18,  // dla_mem word-address width
    parameter int unsigned MEM_RD_LAT = 3,  // dla_mem read latency (cycles)
    parameter int unsigned RD_FIFO_DEPTH = MEM_RD_LAT + 3,  // >= MEM_RD_LAT + 1 for 1 beat/cycle
    parameter bit          RANDOM_STALL  = 1'b0  // verification only: LFSR back-pressure
) (
    input logic clk_i,
    input logic rst_ni,

    // ---------------- NVDLA DBB (AXI subset) ----------------
    input  logic        aw_valid_i,
    output logic        aw_ready_o,
    input  logic [ 7:0] aw_id_i,
    input  logic [ 3:0] aw_len_i,
    input  logic [31:0] aw_addr_i,
    input  logic        w_valid_i,
    output logic        w_ready_o,
    input  logic [63:0] w_data_i,
    input  logic [ 7:0] w_strb_i,
    input  logic        w_last_i,
    output logic        b_valid_o,
    input  logic        b_ready_i,
    output logic [ 7:0] b_id_o,
    input  logic        ar_valid_i,
    output logic        ar_ready_o,
    input  logic [ 7:0] ar_id_i,
    input  logic [ 3:0] ar_len_i,
    input  logic [31:0] ar_addr_i,
    output logic        r_valid_o,
    input  logic        r_ready_i,
    output logic [ 7:0] r_id_o,
    output logic        r_last_o,
    output logic [63:0] r_data_o,

    // ---------------- memory ----------------
    output logic              mem_a_en_o,
    output logic [MEM_AW-1:0] mem_a_addr_o,
    input  logic [      63:0] mem_a_rdata_i,

    output logic              mem_b_en_o,     // == write enable (writes only)
    output logic [MEM_AW-1:0] mem_b_addr_o,
    output logic [      63:0] mem_b_wdata_o,
    output logic [       7:0] mem_b_be_o,
    output logic              mem_b_busy_o,   // port B used this cycle

    output logic              err_o           // sticky: protocol/addr error (debug)
);

  // ======================================================================
  // optional random back-pressure (AXI-legal: only READY/issue is throttled,
  // VALIDs are never withdrawn). Used to show that results do not depend on timing.
  // ======================================================================
  logic st_ar, st_aw, st_rd, st_wr;
  if (RANDOM_STALL) begin : g_stall
    logic [31:0] lfsr;
    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) lfsr <= 32'hACE1_2468;
      else lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    end
    assign st_ar = lfsr[5:4] == 2'b00;
    assign st_aw = lfsr[13:12] == 2'b00;
    assign st_rd = lfsr[21:20] == 2'b00;
    assign st_wr = lfsr[29:28] == 2'b00;
  end else begin : g_nostall
    assign {st_ar, st_aw, st_rd, st_wr} = '0;
  end

  // ======================================================================
  // read path
  // ======================================================================
  localparam int unsigned ARW = 8 + 4 + 32;
  logic [ARW-1:0] arq_data;
  logic arq_empty, arq_full;
  logic arq_pop;

  dla_sync_fifo #(
      .WIDTH(ARW),
      .DEPTH(2)
  ) i_arq (
      .clk_i,
      .rst_ni,
      .push_i (ar_valid_i && ar_ready_o),
      .data_i ({ar_id_i, ar_len_i, ar_addr_i}),
      .pop_i  (arq_pop),
      .data_o (arq_data),
      .empty_o(arq_empty),
      .full_o (arq_full),
      .count_o()
  );
  assign ar_ready_o = !arq_full && !st_ar;

  // active read burst
  logic              rb_active;
  logic [       7:0] rb_id;
  logic [       4:0] rb_left;  // beats left to issue
  logic [MEM_AW-1:0] rb_addr;

  // read-data FIFO + credit accounting
  localparam int unsigned RW = 8 + 1 + 64;
  logic [RW-1:0] rq_data;
  logic rq_empty, rq_full;
  logic [$clog2(RD_FIFO_DEPTH):0] rq_count;
  // reads in flight inside dla_mem (MEM_RD_LAT-deep pipeline)
  logic [MEM_RD_LAT-1:0] rd_v;
  logic [7:0] rd_id[MEM_RD_LAT];
  logic [MEM_RD_LAT-1:0] rd_last;
  logic [$clog2(MEM_RD_LAT+1)-1:0] rd_inflight;
  always_comb begin
    rd_inflight = '0;
    for (int k = 0; k < MEM_RD_LAT; k++) rd_inflight += rd_v[k];
  end

  wire  credit_ok = (32'(rq_count) + 32'(rd_inflight)) < RD_FIFO_DEPTH;
  wire  rd_issue = rb_active && credit_ok && !st_rd;

  // load the next burst when idle or while the last beat of the current one issues
  assign arq_pop      = !arq_empty && (!rb_active || (rd_issue && rb_left == 5'd1));
  assign mem_a_en_o   = rd_issue;
  assign mem_a_addr_o = rb_addr;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rb_active <= 1'b0;
      rb_id <= '0;
      rb_left <= '0;
      rb_addr <= '0;
      rd_v <= '0;
      rd_last <= '0;
      for (int k = 0; k < MEM_RD_LAT; k++) rd_id[k] <= '0;
    end else begin
      rd_v[0] <= rd_issue;
      rd_id[0] <= rb_id;
      rd_last[0] <= (rb_left == 5'd1);
      for (int k = 1; k < MEM_RD_LAT; k++) begin
        rd_v[k] <= rd_v[k-1];
        rd_id[k] <= rd_id[k-1];
        rd_last[k] <= rd_last[k-1];
      end
      if (rd_issue) begin
        rb_addr <= rb_addr + 1'b1;
        rb_left <= rb_left - 5'd1;
        if (rb_left == 5'd1) rb_active <= 1'b0;
      end
      if (arq_pop) begin  // overrides the update above
        rb_active <= 1'b1;
        rb_id <= arq_data[43:36];
        rb_left <= {1'b0, arq_data[35:32]} + 5'd1;
        rb_addr <= arq_data[MEM_AW+2:3];
      end
    end
  end

  dla_sync_fifo #(
      .WIDTH(RW),
      .DEPTH(RD_FIFO_DEPTH)
  ) i_rq (
      .clk_i,
      .rst_ni,
      .push_i (rd_v[MEM_RD_LAT-1]),
      .data_i ({rd_id[MEM_RD_LAT-1], rd_last[MEM_RD_LAT-1], mem_a_rdata_i}),
      .pop_i  (r_valid_o && r_ready_i),
      .data_o (rq_data),
      .empty_o(rq_empty),
      .full_o (rq_full),
      .count_o(rq_count)
  );
  assign r_valid_o = !rq_empty;
  assign r_id_o    = rq_data[72:65];
  assign r_last_o  = rq_data[64];
  assign r_data_o  = rq_data[63:0];

  // ======================================================================
  // write path
  // ======================================================================
  logic [ARW-1:0] awq_data;
  logic awq_empty, awq_full, awq_pop;

  dla_sync_fifo #(
      .WIDTH(ARW),
      .DEPTH(2)
  ) i_awq (
      .clk_i,
      .rst_ni,
      .push_i (aw_valid_i && aw_ready_o),
      .data_i ({aw_id_i, aw_len_i, aw_addr_i}),
      .pop_i  (awq_pop),
      .data_o (awq_data),
      .empty_o(awq_empty),
      .full_o (awq_full),
      .count_o()
  );
  assign aw_ready_o = !awq_full && !st_aw;

  logic              wb_active;
  logic [       7:0] wb_id;
  logic [       4:0] wb_left;
  logic [MEM_AW-1:0] wb_addr;

  logic bq_empty, bq_full;
  logic [7:0] bq_data;

  // accept a W beat only inside a burst; the last beat also needs B-FIFO room
  wire wb_last = (wb_left == 5'd1);
  assign w_ready_o = wb_active && !(wb_last && bq_full) && !st_wr;
  wire w_fire = w_valid_i && w_ready_o;
  assign awq_pop = !awq_empty && (!wb_active || (w_fire && wb_last));

  assign mem_b_en_o    = w_fire;
  assign mem_b_addr_o  = wb_addr;
  assign mem_b_wdata_o = w_data_i;
  assign mem_b_be_o    = w_strb_i;
  assign mem_b_busy_o  = w_fire;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      wb_active <= 1'b0;
      wb_id <= '0;
      wb_left <= '0;
      wb_addr <= '0;
      err_o <= 1'b0;
    end else begin
      if (w_fire) begin
        wb_addr <= wb_addr + 1'b1;
        wb_left <= wb_left - 5'd1;
        if (wb_last) wb_active <= 1'b0;
        if (w_last_i != wb_last) err_o <= 1'b1;  // WLAST mismatch
      end
      if (awq_pop) begin  // overrides the update above
        wb_active <= 1'b1;
        wb_id <= awq_data[43:36];
        wb_left <= {1'b0, awq_data[35:32]} + 5'd1;
        wb_addr <= awq_data[MEM_AW+2:3];
      end
    end
  end

  dla_sync_fifo #(
      .WIDTH(8),
      .DEPTH(4)
  ) i_bq (
      .clk_i,
      .rst_ni,
      .push_i (w_fire && wb_last),
      .data_i (wb_id),
      .pop_i  (b_valid_o && b_ready_i),
      .data_o (bq_data),
      .empty_o(bq_empty),
      .full_o (bq_full),
      .count_o()
  );
  assign b_valid_o = !bq_empty;
  assign b_id_o    = bq_data;

  logic unused;
  assign unused = rq_full ^ (|ar_addr_i[2:0]) ^ (|aw_addr_i[2:0]);

endmodule
