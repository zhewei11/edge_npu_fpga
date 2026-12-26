// SPDX-License-Identifier: Apache-2.0
// npu_cop: the NPU as a stand-alone coprocessor (the role NVDLA has in an SoC), in any size.
//
//   host CPU --AXI4-Lite--> npu_host (registers, doorbell, interrupt)
//                              npu_cmd (command lists) ----------------> CORES x { npu_engine (N x N MACs) + npu_lbuf (KB) }
//   DRAM <=====AXI4, XB bytes===> npu_load_dma, npu_store_dma ===========^
//
// The host shares no memory with it except DRAM. It writes a command list there, rings the doorbell once and gets an interrupt;
// the NPU fetches commands, weights and tensors itself. Engines, load and store run at the same time; WAIT commands order them.
// External addresses are region + offset: the host sets the regions, and no transfer leaves them.
//
// Size (all of it: these parameters; software reads them from CONFIG and CONFIG2):
//   N      8, 16, 32: an engine has N x N multipliers, moves N bytes per cycle and computes N results per cycle
//   CORES  1 .. 8 engines, each with its own local buffer; they share a layer row by row
//   RQ     requantisers per engine: N, N / 2 or N / 4 (the array then waits for its results if kernels are small)
//   KB     local buffer per engine, power of two, at least 64; the TFLite kernels need 16 x N
//   WAW    weight buffer per engine: 2^WAW words of N x N bytes; the TFLite kernels need 4096 / N words
//   XB     bytes per AXI word: 8, 16, 32, at most N
//
// Command words (64 bit), opcode in [63:56]. "engines" is a bit mask; 0 stands for all (STORE: the first one).
//   0 NOP
//   1 REG     [47:40] engines, [36:32] job register, [31:0] value; waits until the engines can take a new job. Register 0 = 1 starts it.
//   2 LOAD    DRAM -> local, 3 words:  {op, region[55:52], 4'b0, offset[47:0]}, {rows[63:48], len[47:24], local[23:0]},
//   3 STORE   local -> DRAM            {engines[63:56], local step[55:32], external step[31:0]} (bytes, signed). Any alignment.
//             A LOAD may go to several engines. Up to 8 LOADs and 8 STOREs are queued.
//   4 WAIT    [47:40] engines, [0] idle, [1] loads done, [2] stores done (acknowledged by the memory),
//             [3] the last job started is being computed, so all jobs before it are finished, [4] all stores but the last are done
//   5 SIGNAL  [31:0] -> FENCE register, [32] interrupt
//   6 END     waits for everything, then interrupt
module npu_cop #(
    parameter N     = 8,
    parameter CORES = 1,
    parameter RQ    = N,
    parameter KB    = 512,
    parameter WAW   = (N == 8) ? 10 : 9,
    parameter XB    = 8,
    parameter BANKS = 4,         // of a local buffer: more banks, fewer collisions between DMA and engine
    parameter PAW   = 49,        // AXI address width, 49 .. 64 (Zynq UltraScale+ HP/HPC ports: 49)
    parameter MAXB  = 16,        // words per burst, at most 128
    parameter OST   = 16         // bursts in flight in each direction, at most 16
) (
    input  wire            aclk,
    input  wire            aresetn,
    output wire            irq_o,
    // host registers: AXI4-Lite, 32 bit
    input  wire [11:0]     s_axi_awaddr,
    input  wire            s_axi_awvalid,
    output wire            s_axi_awready,
    input  wire [31:0]     s_axi_wdata,
    input  wire [3:0]      s_axi_wstrb,           // whole words only: anything else is ignored
    input  wire            s_axi_wvalid,
    output wire            s_axi_wready,
    output wire [1:0]      s_axi_bresp,
    output wire            s_axi_bvalid,
    input  wire            s_axi_bready,
    input  wire [11:0]     s_axi_araddr,
    input  wire            s_axi_arvalid,
    output wire            s_axi_arready,
    output wire [31:0]     s_axi_rdata,
    output wire [1:0]      s_axi_rresp,
    output wire            s_axi_rvalid,
    input  wire            s_axi_rready,
    // DRAM: AXI4. Read ID 0 = commands, 1 = data
    output reg  [PAW-1:0]  m_axi_araddr,
    output reg  [7:0]      m_axi_arlen,
    output reg             m_axi_arid,
    output wire [2:0]      m_axi_arsize,
    output wire [1:0]      m_axi_arburst,
    output wire [3:0]      m_axi_arcache,
    output wire [2:0]      m_axi_arprot,
    output reg             m_axi_arvalid,
    input  wire            m_axi_arready,
    input  wire [8*XB-1:0] m_axi_rdata,
    input  wire            m_axi_rid,
    input  wire [1:0]      m_axi_rresp,
    input  wire            m_axi_rlast,
    input  wire            m_axi_rvalid,
    output wire            m_axi_rready,
    output wire [PAW-1:0]  m_axi_awaddr,
    output wire [7:0]      m_axi_awlen,
    output wire            m_axi_awid,
    output wire [2:0]      m_axi_awsize,
    output wire [1:0]      m_axi_awburst,
    output wire [3:0]      m_axi_awcache,
    output wire [2:0]      m_axi_awprot,
    output wire            m_axi_awvalid,
    input  wire            m_axi_awready,
    output wire [8*XB-1:0] m_axi_wdata,
    output wire [XB-1:0]   m_axi_wstrb,
    output wire            m_axi_wlast,
    output wire            m_axi_wvalid,
    input  wire            m_axi_wready,
    input  wire            m_axi_bid,
    input  wire [1:0]      m_axi_bresp,
    input  wire            m_axi_bvalid,
    output wire            m_axi_bready
);
  generate
    if (!(N == 8 || N == 16 || N == 32) || CORES < 1 || CORES > 8 || !(RQ == N || 2 * RQ == N || 4 * RQ == N) || XB < 8 || XB > N ||
        (KB & (KB - 1)) != 0 || KB < 64 || KB > 1024 || BANKS < 2 || BANKS > 16 || (BANKS & (BANKS - 1)) != 0 || WAW < 6 || WAW > 12 ||
        (XB & (XB - 1)) != 0 || PAW < 49 || PAW > 64 || MAXB < 1 || MAXB > 128 || OST < 1 || OST > 16) begin : g_check
      npu_cop_parameters_not_supported i_stop ();
    end
  endgenerate
  localparam AW = 20;
  wire clk = aclk;
  wire rst = !aresetn;
  localparam [3:0] E_OPCODE = 4'd1, E_REGION = 4'd3, E_SHORT = 4'd2, E_READ = 4'd4, E_WRITE = 4'd5, E_ABORT = 4'd6, E_LIST = 4'd7;
  localparam [31:0] VERSION = 32'h0002_0000;      // upper half: changes when commands, job registers or flags do; the driver compares it
  localparam [7:0] C_N = N, C_WAW = WAW, C_CORES = CORES, C_RQ = RQ, C_XB = XB, C_BANKS = BANKS;
  localparam [15:0] C_KB = KB;

  // ================================================================= host registers, errors, counters
  reg  [3:0]  err;                                // code of the first error; cleared by the doorbell
  wire        failed = (err != 0);
  wire        busy, door, abort, bad_op, bad_list, starved, rd_busy, wr_busy, rd_err, wr_err;
  wire [CORES-1:0] e_busy, e_free;
  wire        core_busy = |e_busy;
  wire [2:0]  irq_set;
  wire [31:0] fence, n_cmd, door_n;
  reg  [31:0] n_cyc, n_core, n_rd, n_wr;
  wire [PAW-1:0] list_a;
  wire [4*PAW-1:0] rg_base;
  wire [4*48-1:0] rg_size;
  wire [3:0] ax_cache;
  wire [2:0] ax_prot;
  npu_host #(.PAW(PAW), .CONFIG({C_N, C_WAW, C_KB}), .CONFIG2({C_BANKS, C_XB, C_RQ, C_CORES}), .VERSION(VERSION)) i_host (
      .clk(clk), .rst(rst), .irq_o(irq_o), .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
      .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
      .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready), .s_axi_rdata(s_axi_rdata), .s_axi_rvalid(s_axi_rvalid),
      .s_axi_rready(s_axi_rready), .busy(busy), .core_busy(core_busy), .rd_busy(rd_busy), .wr_busy(wr_busy), .err(err), .irq_set(irq_set),
      .fence(fence), .n_cmd(n_cmd), .n_cyc(n_cyc), .n_core(n_core), .n_rd(n_rd), .n_wr(n_wr),
      .door(door), .abort(abort), .door_n(door_n), .list_a(list_a), .ax_cache(ax_cache), .ax_prot(ax_prot), .rg_base(rg_base), .rg_size(rg_size));
  assign s_axi_bresp = 2'b00;
  assign s_axi_rresp = 2'b00;

  wire r_cmd = m_axi_rvalid && !m_axi_rid, r_dat = m_axi_rvalid && m_axi_rid;
  wire w_go = m_axi_wvalid && m_axi_wready;
  always @(posedge clk) begin
    if (door) begin err <= 4'd0; n_cyc <= 0; n_core <= 0; n_rd <= 0; n_wr <= 0; end
    else begin
      if (busy) n_cyc <= n_cyc + 32'd1;
      if (core_busy) n_core <= n_core + 32'd1;
      if (r_dat) n_rd <= n_rd + 32'd1;
      if (w_go) n_wr <= n_wr + 32'd1;
      if (!failed && busy)
        err <= bad_list ? E_LIST : bad_op ? E_OPCODE : (rd_err || wr_err) ? E_REGION : (m_axi_rvalid && m_axi_rresp[1]) ? E_READ :
               (m_axi_bvalid && m_axi_bresp[1]) ? E_WRITE : abort ? E_ABORT : starved ? E_SHORT : 4'd0;
    end
    if (rst) begin err <= 4'd0; n_cyc <= 0; n_core <= 0; n_rd <= 0; n_wr <= 0; end
  end
  // After an error nothing new starts, bursts under way end, and the engines are reset: a job with wrong parameters could run for hours.
  reg e_rst;
  always @(posedge clk) e_rst <= rst || (failed && busy);

  // ================================================================= commands
  wire cf_v, cf_go, ld_push, st_push, ld_room, st_room, st_wait;
  wire [PAW-1:0] cf_a, dr_a;
  wire [7:0] cf_n, dr_n;
  wire [CORES-1:0] core_we, d_cores;
  wire [4:0] core_ra;
  wire [31:0] core_wd, d_estep;
  wire [3:0] d_region;
  wire [47:0] d_off;
  wire [23:0] d_len;
  wire [15:0] d_rows;
  wire [AW-1:0] d_local, d_lstep;
  npu_cmd #(.PAW(PAW), .AW(AW), .XB(XB), .MAXB(MAXB), .CORES(CORES)) i_cmd (
      .clk(clk), .rst(rst), .door(door), .door_n(door_n), .list_a(list_a), .failed(failed), .busy(busy), .irq_set(irq_set), .bad_op(bad_op), .bad_list(bad_list),
      .starved(starved), .fence(fence), .n_cmd(n_cmd), .ar_valid(cf_v), .ar_addr(cf_a), .ar_beats(cf_n), .ar_ready(cf_go), .r_valid(r_cmd), .r_data(m_axi_rdata),
      .core_we(core_we), .core_ra(core_ra), .core_wd(core_wd), .core_free(e_free), .core_busy(e_busy), .ld_push(ld_push), .st_push(st_push),
      .d_region(d_region), .d_off(d_off), .d_len(d_len), .d_rows(d_rows), .d_estep(d_estep), .d_local(d_local), .d_lstep(d_lstep), .d_cores(d_cores),
      .ld_room(ld_room), .ld_busy(rd_busy), .st_room(st_room), .st_wait(st_wait), .st_busy(wr_busy));
  wire [PAW-1:0] d_base = rg_base[d_region[1:0]*PAW+:PAW];
  wire [47:0] d_size = (d_region[3:2] != 0) ? 48'd0 : rg_size[d_region[1:0]*48+:48];

  // ================================================================= DMA; commands go first on the read address channel
  wire dr_v;
  wire ar_free = !m_axi_arvalid || m_axi_arready;
  assign cf_go = ar_free;
  wire [CORES-1:0] l_en;
  wire [AW-1:0] l_addr, s_addr;
  wire [XB-1:0] l_be;
  npu_load_dma #(.PAW(PAW), .AW(AW), .XB(XB), .MAXB(MAXB), .OST(OST), .CORES(CORES)) i_load (
      .clk(clk), .rst(rst), .flush(failed), .push(ld_push), .base(d_base), .size(d_size), .off(d_off), .len(d_len), .rows(d_rows), .estep(d_estep),
      .local_a(d_local), .lstep(d_lstep), .cores(d_cores), .room(ld_room), .busy(rd_busy), .err(rd_err),
      .ar_valid(dr_v), .ar_addr(dr_a), .ar_beats(dr_n), .ar_ready(ar_free && !cf_v), .r_valid(r_dat), .r_last(m_axi_rlast),
      .l_en(l_en), .l_addr(l_addr), .l_be(l_be));
  always @(posedge clk) begin
    if (ar_free) begin
      m_axi_arvalid <= cf_v || dr_v;
      m_axi_araddr <= cf_v ? cf_a : dr_a;
      m_axi_arlen <= (cf_v ? cf_n : dr_n) - 8'd1;
      m_axi_arid <= !cf_v;
    end
    if (rst) m_axi_arvalid <= 1'b0;
  end
  localparam [2:0] SIZE = $clog2(XB);
  assign m_axi_rready = 1'b1;                     // command words have a place, data goes straight to the local buffers
  assign m_axi_arsize = SIZE;
  assign m_axi_arburst = 2'b01;
  assign m_axi_arcache = ax_cache;
  assign m_axi_arprot = ax_prot;

  wire [CORES-1:0] st_core, st_core_d;            // where the STORE in progress reads; the same, when the data arrives
  wire s_en;
  wire [CORES-1:0] s_ack;
  wire [CORES*8*N-1:0] s_all;
  reg  [8*XB-1:0] s_data;
  integer k;
  always @* begin
    s_data = 0;
    for (k = 0; k < CORES; k = k + 1) if (st_core_d[k]) s_data = s_data | s_all[k*8*N+:8*XB];
  end
  wire [7:0] aw_n;
  npu_store_dma #(.PAW(PAW), .AW(AW), .XB(XB), .MAXB(MAXB), .OST(OST), .CORES(CORES)) i_store (
      .clk(clk), .rst(rst), .flush(failed), .push(st_push), .base(d_base), .size(d_size), .off(d_off), .len(d_len), .rows(d_rows), .estep(d_estep),
      .local_a(d_local), .lstep(d_lstep), .core(d_cores), .room(st_room), .waiting(st_wait), .busy(wr_busy), .err(wr_err), .from(st_core), .from_d(st_core_d), .s_en(s_en), .s_addr(s_addr), .s_ack(|s_ack), .s_data(s_data),
      .aw_valid(m_axi_awvalid), .aw_addr(m_axi_awaddr), .aw_beats(aw_n), .aw_ready(m_axi_awready),
      .w_valid(m_axi_wvalid), .w_last(m_axi_wlast), .w_data(m_axi_wdata), .w_strb(m_axi_wstrb), .w_ready(m_axi_wready), .b_valid(m_axi_bvalid));
  assign m_axi_awlen = aw_n - 8'd1;
  assign m_axi_awid = 1'b0;
  assign m_axi_awsize = SIZE;
  assign m_axi_awburst = 2'b01;
  assign m_axi_awcache = ax_cache;
  assign m_axi_awprot = ax_prot;
  assign m_axi_bready = 1'b1;

  // ================================================================= engines
  wire [8*N-1:0] l_data = m_axi_rdata;            // upper bytes: not enabled
  wire [N-1:0] l_ben = l_be;
  genvar c;
  generate
    for (c = 0; c < CORES; c = c + 1) begin : g_core
      wire r_en, p_en, p_ack, w_en, w_ack;
      wire [AW-1:0] r_a, p_a, w_a;
      wire [N-1:0] w_be;
      wire [8*N-1:0] r_d, p_d, w_d;
      npu_engine #(.N(N), .RQ(RQ), .WAW(WAW), .AW(AW)) i_engine (
          .clk(clk), .rst(e_rst), .reg_we(core_we[c]), .reg_addr(core_ra), .reg_wdata(core_wd), .job_free(e_free[c]), .busy(e_busy[c]),
          .r_en(r_en), .r_addr(r_a), .r_data(r_d), .p_en(p_en), .p_addr(p_a), .p_ack(p_ack), .p_data(p_d),
          .w_en(w_en), .w_addr(w_a), .w_be(w_be), .w_data(w_d), .w_ack(w_ack));
      npu_lbuf #(.N(N), .KB(KB), .BANKS(BANKS), .AW(AW)) i_lbuf (
          .clk(clk), .dl_en(l_en[c]), .dl_be(l_ben), .dl_addr(l_addr), .dl_data(l_data),
          .w_en(w_en), .w_be(w_be), .w_addr(w_a), .w_data(w_d), .w_ack(w_ack),
          .s_en(s_en && st_core[c]), .s_addr(s_addr), .s_ack(s_ack[c]), .s_data(s_all[c*8*N+:8*N]),
          .r_en(r_en), .r_addr(r_a), .r_data(r_d), .p_en(p_en), .p_addr(p_a), .p_ack(p_ack), .p_data(p_d));
    end
  endgenerate
endmodule
