// SPDX-License-Identifier: Apache-2.0
// npu_host: AXI4-Lite registers and interrupt of the coprocessor (map: docs/npu_coprocessor.md).
module npu_host #(
    parameter PAW     = 49,
    parameter CONFIG  = 32'd0,
    parameter CONFIG2 = 32'd0,
    parameter VERSION = 32'd0
) (
    input  wire            clk, rst,
    output wire            irq_o,
    input  wire [11:0]     s_axi_awaddr,
    input  wire            s_axi_awvalid,
    output wire            s_axi_awready,
    input  wire [31:0]     s_axi_wdata,
    input  wire [3:0]      s_axi_wstrb,
    input  wire            s_axi_wvalid,
    output wire            s_axi_wready,
    output reg             s_axi_bvalid,
    input  wire            s_axi_bready,
    input  wire [11:0]     s_axi_araddr,
    input  wire            s_axi_arvalid,
    output wire            s_axi_arready,
    output reg  [31:0]     s_axi_rdata,
    output reg             s_axi_rvalid,
    input  wire            s_axi_rready,
    input  wire            busy, core_busy, rd_busy, wr_busy,
    input  wire [3:0]      err,
    input  wire [2:0]      irq_set,               // done, signal, error
    input  wire [31:0]     fence, n_cmd, n_cyc, n_core, n_rd, n_wr,
    output reg             door, abort,
    output reg  [31:0]     door_n,
    output reg  [PAW-1:0]  list_a,
    output reg  [3:0]      ax_cache,              // AxCACHE and AxPROT of all transfers
    output reg  [2:0]      ax_prot,
    output wire [4*PAW-1:0] rg_base,
    output wire [4*48-1:0] rg_size
);
  reg [2:0] irq_en, irq_st;
  reg [PAW-1:0] base[0:3];
  reg [47:0] size[0:3];
  integer k;
  genvar i;
  generate for (i = 0; i < 4; i = i + 1) begin : g_rg assign rg_base[i*PAW+:PAW] = base[i]; assign rg_size[i*48+:48] = size[i]; end endgenerate

  wire hw = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
  wire we = hw && (&s_axi_wstrb);                 // only whole words: width converters also send words without any valid byte
  wire hr = s_axi_arvalid && !s_axi_rvalid;
  assign s_axi_awready = hw;
  assign s_axi_wready  = hw;
  assign s_axi_arready = hr;
  assign irq_o = |(irq_st & irq_en);
  wire [1:0] wrg = s_axi_awaddr[5:4], rrg = s_axi_araddr[5:4];
  wire [63:0] rb = {{(64-PAW){1'b0}}, base[rrg]};
  always @(posedge clk) begin
    door <= 1'b0;
    abort <= 1'b0;
    irq_st <= irq_st | irq_set;
    if (s_axi_bready) s_axi_bvalid <= 1'b0;
    if (hw) s_axi_bvalid <= 1'b1;
    if (we) begin
      if (s_axi_awaddr[11:6] == 6'd1) case (s_axi_awaddr[3:2])       // 0x40: 4 regions x {base lo, base hi, size lo, size hi}
        2'd0: base[wrg][31:0] <= s_axi_wdata;
        2'd1: base[wrg][PAW-1:32] <= s_axi_wdata[PAW-33:0];
        2'd2: size[wrg][31:0] <= s_axi_wdata;
        2'd3: size[wrg][47:32] <= s_axi_wdata[15:0];
      endcase else case (s_axi_awaddr[11:2])
        10'd2: abort <= s_axi_wdata[0];
        10'd3: irq_en <= s_axi_wdata[2:0];
        10'd4: irq_st <= (irq_st & ~s_axi_wdata[2:0]) | irq_set;     // write 1 to clear
        10'd6: list_a[31:0] <= s_axi_wdata;
        10'd7: list_a[PAW-1:32] <= s_axi_wdata[PAW-33:0];
        10'd8: begin door <= !busy && !door; door_n <= s_axi_wdata; end   // ignored while busy
        10'd32: if (!busy && !door) {ax_prot, ax_cache} <= s_axi_wdata[6:0];     // 0x80; must not change during a transfer
        default: ;
      endcase
    end
    if (s_axi_rready) s_axi_rvalid <= 1'b0;
    if (hr) begin
      s_axi_rvalid <= 1'b1;
      if (s_axi_araddr[11:6] == 6'd1) case (s_axi_araddr[3:2])
        2'd0: s_axi_rdata <= rb[31:0];
        2'd1: s_axi_rdata <= rb[63:32];
        2'd2: s_axi_rdata <= size[rrg][31:0];
        2'd3: s_axi_rdata <= {16'b0, size[rrg][47:32]};
      endcase else case (s_axi_araddr[11:2])
        10'd0:  s_axi_rdata <= 32'h4e505543;                         // 0x00 ID "NPUC"
        10'd1:  s_axi_rdata <= CONFIG;                               // 0x04
        10'd2:  s_axi_rdata <= {20'b0, err, 4'b0, wr_busy, rd_busy, core_busy, busy || door};   // 0x08 STATUS / write 1: abort
        10'd3:  s_axi_rdata <= {29'b0, irq_en};                      // 0x0c IRQ_ENABLE
        10'd4:  s_axi_rdata <= {29'b0, irq_st};                      // 0x10 IRQ_STATUS
        10'd5:  s_axi_rdata <= fence;                                // 0x14 FENCE
        10'd9:  s_axi_rdata <= n_cmd;                                // 0x24 command words executed
        10'd10: s_axi_rdata <= n_cyc;                                // 0x28 cycles of this list
        10'd11: s_axi_rdata <= n_core;                               // 0x2c of which a core was busy
        10'd12: s_axi_rdata <= n_rd;                                 // 0x30 data words read
        10'd13: s_axi_rdata <= n_wr;                                 // 0x34 data words written
        10'd14: s_axi_rdata <= CONFIG2;                              // 0x38
        10'd15: s_axi_rdata <= VERSION;                              // 0x3c
        10'd32: s_axi_rdata <= {25'b0, ax_prot, ax_cache};           // 0x80
        default: s_axi_rdata <= 32'd0;                               // 0x18/0x1c list address, 0x20 words + doorbell
      endcase
    end
    if (rst) begin
      irq_en <= 0; irq_st <= 0; s_axi_bvalid <= 1'b0; s_axi_rvalid <= 1'b0; door <= 1'b0; abort <= 1'b0;
      ax_cache <= 4'b0011; ax_prot <= 3'b010;                        // normal, not cacheable, bufferable; data, non-secure
      for (k = 0; k < 4; k = k + 1) size[k] <= 48'd0;                // nothing is reachable until the host allows it
    end
  end
endmodule
