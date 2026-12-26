// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// dla_mem: single-clock, two-port, 64-bit RAM with byte enables.
//
// Holds the NVDLA "system memory" (weights, descriptors, activations, I/O
// tensors). Both ports run on the NVDLA core clock:
//   port A : read-only  -> NVDLA DBB read channel
//   port B : read/write -> NVDLA DBB write channel + X-HEEP CPU/DMA (via CDC)
//
// Written in the Vivado UltraRAM inference template style (RAM_STYLE="ultra":
// 2 MiB = 64 URAM288 on ZCU104; "block" for BRAM; a plain array in simulation):
//   * port B is NO_CHANGE (a write does not update the read data), the only write
//     mode UltraRAM supports
//   * RD_LAT-1 enable-qualified output pipeline stages after the array read, which
//     Vivado absorbs into the URAM output / cascade registers, so a deep cascade of
//     64 URAMs still closes timing at the NVDLA clock. Read latency = RD_LAT cycles.
module dla_mem #(
    parameter int unsigned DEPTH     = 262144,  // 64-bit words (262144 * 8 B = 2 MiB)
    parameter              RAM_STYLE = "ultra",
    parameter int unsigned RD_LAT    = 3,       // >= 1
    localparam int unsigned AW       = $clog2(DEPTH)
) (
    input  logic          clk_i,
    // port A (read)
    input  logic          a_en_i,
    input  logic [AW-1:0] a_addr_i,
    output logic [  63:0] a_rdata_o,
    // port B (read/write, NO_CHANGE)
    input  logic          b_en_i,
    input  logic          b_we_i,
    input  logic [   7:0] b_be_i,
    input  logic [AW-1:0] b_addr_i,
    input  logic [  63:0] b_wdata_i,
    output logic [  63:0] b_rdata_o
);

  (* ram_style = RAM_STYLE *) logic [63:0] mem[DEPTH];
  logic [63:0] a_q, b_q;

  always_ff @(posedge clk_i) begin
    if (a_en_i) a_q <= mem[a_addr_i];
  end

  always_ff @(posedge clk_i) begin
    if (b_en_i) begin
      if (b_we_i) begin
        for (int i = 0; i < 8; i++) begin
          if (b_be_i[i]) mem[b_addr_i][i*8+:8] <= b_wdata_i[i*8+:8];
        end
      end else begin
        b_q <= mem[b_addr_i];
      end
    end
  end

  if (RD_LAT <= 1) begin : g_lat1
    assign a_rdata_o = a_q;
    assign b_rdata_o = b_q;
  end else begin : g_pipe
    localparam int unsigned NP = RD_LAT - 1;
    logic [NP-1:0] a_en_p, b_en_p;
    logic [63:0] a_p[NP], b_p[NP];
    always_ff @(posedge clk_i) begin
      a_en_p[0] <= a_en_i;
      b_en_p[0] <= b_en_i && !b_we_i;
      if (a_en_p[0]) a_p[0] <= a_q;
      if (b_en_p[0]) b_p[0] <= b_q;
      for (int k = 1; k < NP; k++) begin
        a_en_p[k] <= a_en_p[k-1];
        b_en_p[k] <= b_en_p[k-1];
        if (a_en_p[k]) a_p[k] <= a_p[k-1];
        if (b_en_p[k]) b_p[k] <= b_p[k-1];
      end
    end
    assign a_rdata_o = a_p[NP-1];
    assign b_rdata_o = b_p[NP-1];
  end

`ifdef DLA_MEM_DPI
`ifdef VERILATOR
  // Back-door access for the C++ testbenches (image preload / result dump).
  export "DPI-C" function dla_mem_read64;
  export "DPI-C" function dla_mem_write64;
  function automatic longint unsigned dla_mem_read64(input int unsigned word);
    return mem[word[AW-1:0]];
  endfunction
  function automatic void dla_mem_write64(input int unsigned word, input longint unsigned data);
    mem[word[AW-1:0]] = data;
  endfunction
`endif
`endif

endmodule
