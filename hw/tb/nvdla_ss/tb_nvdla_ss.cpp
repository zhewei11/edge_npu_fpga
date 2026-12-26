// Host co-simulation of nvdla_subsystem (NVDLA nv_small RTL + bridges + tensor memory).
//
// The NVDLA KMD firmware, sw/nvdla_bm and the MTCNN application are compiled for the
// host and talk to the verilated RTL through the nvdla_bm HAL implemented here:
//   * register accesses -> X-HEEP reg_intf port (-> nvdla_reg2csb -> CSB)
//   * tensor memory     -> DPI back-door of dla_mem (fast), or the OBI/CDC port
//   * interrupt         -> clocks are advanced until irq_o is asserted
//
//   VTb +image=build/dla_image/dla_image.bin +frame=frame.rgb [+json=out.json]
//   VTb +image=... +net=rnet +in=input.bin +outdir=dir      (single-network test)
// SPDX-License-Identifier: Apache-2.0
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "Vnvdla_subsystem.h"
#include "Vnvdla_subsystem__Dpi.h"
#include "svdpi.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_fst_c.h"
#endif

extern "C" {
#include "dla_nets.h"
#include "mtcnn.h"
#include "nvdla_bm.h"
#include "nvdla_bm_hal.h"
}

static Vnvdla_subsystem *top;
static VerilatedContext *ctx;
#if VM_TRACE
static VerilatedFstC *tfp;
#endif
static uint64_t t_now = 0;                  // ps
static uint64_t sys_half = 3333, dla_half = 500;  // 150 MHz / 1 GHz-ish ratio by default
static uint64_t next_sys = 0, next_dla = 0;
static uint64_t sys_cycles = 0, dla_cycles = 0;
static svScope mem_scope;
static int log_level = 1;
static bool use_obi_port = false;  // tensor memory via OBI/CDC instead of back-door

static void eval_dump() {
  top->eval();
#if VM_TRACE
  if (tfp) tfp->dump(t_now);
#endif
}

// advance to the next clock edge (either clock)
static void step_edge() {
  uint64_t t = next_sys < next_dla ? next_sys : next_dla;
  t_now = t;
  ctx->time(t_now);
  if (next_sys == t) {
    top->sys_clk_i = !top->sys_clk_i;
    if (top->sys_clk_i) sys_cycles++;
    next_sys += sys_half;
  }
  if (next_dla == t) {
    top->dla_clk_i = !top->dla_clk_i;
    if (top->dla_clk_i) dla_cycles++;
    next_dla += dla_half;
  }
  eval_dump();
}

// run until just after the next rising edge of sys_clk
static void tick_sys() {
  uint64_t c = sys_cycles;
  while (sys_cycles == c) step_edge();
}

// ------------------------------------------------------------------ reg port
static uint32_t reg_xfer(bool write, uint32_t off, uint32_t wdata) {
  top->reg_valid_i = 1;
  top->reg_write_i = write;
  top->reg_addr_i = 0x200C0000u + off;  // X-HEEP window base; only [17:2] is used
  top->reg_wdata_i = wdata;
  top->eval();
  for (int guard = 0; guard < 100000; guard++) {
    if (top->reg_ready_o) {
      uint32_t r = top->reg_rdata_o;
      tick_sys();
      top->reg_valid_i = 0;
      top->eval();
      return r;
    }
    tick_sys();
  }
  fprintf(stderr, "[tb] CSB %s 0x%05x timed out\n", write ? "write" : "read", off);
  exit(2);
}

// ------------------------------------------------------------------ OBI port
static uint32_t obi_xfer(bool we, uint32_t addr, uint32_t wdata, uint8_t be) {
  top->obi_req_i = 1;
  top->obi_we_i = we;
  top->obi_addr_i = addr;
  top->obi_wdata_i = wdata;
  top->obi_be_i = be;
  top->eval();
  while (!top->obi_gnt_o) tick_sys();
  tick_sys();
  top->obi_req_i = 0;
  top->eval();
  while (!top->obi_rvalid_o) tick_sys();
  uint32_t r = top->obi_rdata_o;
  tick_sys();
  return r;
}

// ------------------------------------------------------------------ memory
static uint32_t word_of(uint32_t addr) { return (addr - DLA_MEM_BASE) >> 3; }

static uint8_t mem_rd8(uint32_t addr) {
  if (use_obi_port) return (uint8_t)(obi_xfer(false, addr & ~3u, 0, 0xF) >> (8 * (addr & 3)));
  svSetScope(mem_scope);
  uint64_t w = dla_mem_read64(word_of(addr));
  return (uint8_t)(w >> (8 * (addr & 7)));
}

static void mem_rd(uint32_t addr, uint8_t *dst, uint32_t len) {
  if (use_obi_port) { for (uint32_t i = 0; i < len; i++) dst[i] = mem_rd8(addr + i); return; }
  svSetScope(mem_scope);
  while (len) {
    uint64_t w = dla_mem_read64(word_of(addr));
    uint32_t o = addr & 7, n = 8 - o < len ? 8 - o : len;
    for (uint32_t i = 0; i < n; i++) dst[i] = (uint8_t)(w >> (8 * (o + i)));
    addr += n; dst += n; len -= n;
  }
}

static void mem_wr(uint32_t addr, const uint8_t *src, uint32_t len) {
  if (use_obi_port) {
    for (uint32_t i = 0; i < len; i++) {
      uint32_t a = addr + i;
      obi_xfer(true, a & ~3u, (uint32_t)src[i] << (8 * (a & 3)), (uint8_t)(1u << (a & 3)));
    }
    return;
  }
  svSetScope(mem_scope);
  while (len) {
    uint32_t wi = word_of(addr), o = addr & 7, n = 8 - o < len ? 8 - o : len;
    uint64_t w = (o == 0 && n == 8) ? 0 : dla_mem_read64(wi);
    for (uint32_t i = 0; i < n; i++) {
      w &= ~(0xFFull << (8 * (o + i)));
      w |= (uint64_t)src[i] << (8 * (o + i));
    }
    dla_mem_write64(wi, w);
    addr += n; src += n; len -= n;
  }
}

// ------------------------------------------------------------------ HAL
extern "C" {
uint32_t nvdla_hal_reg_read(uint32_t off) { return reg_xfer(false, off, 0); }
void nvdla_hal_reg_write(uint32_t off, uint32_t val) { reg_xfer(true, off, val); }
void nvdla_hal_mem_read(uint32_t addr, void *dst, uint32_t len) { mem_rd(addr, (uint8_t *)dst, len); }
void nvdla_hal_mem_write(uint32_t addr, const void *src, uint32_t len) {
  mem_wr(addr, (const uint8_t *)src, len);
}
void nvdla_hal_mem_copy(uint32_t dst, uint32_t src, uint32_t len) {
  std::vector<uint8_t> tmp(len);
  mem_rd(src, tmp.data(), len);
  mem_wr(dst, tmp.data(), len);
}
void *nvdla_hal_mem_ptr(uint32_t) { return nullptr; }
void nvdla_hal_wait_irq(void) {
  for (uint64_t guard = 0; !top->irq_o; guard++) {
    tick_sys();
    if (guard > 200000000ull) { fprintf(stderr, "[tb] no NVDLA interrupt\n"); exit(3); }
  }
}
void nvdla_hal_irq_done(void) {}
uint64_t nvdla_hal_time(void) { return dla_cycles; }  // NVDLA core-clock cycles
void nvdla_hal_vlog(int level, const char *fmt, va_list ap) {
  if (level > log_level) return;
  vfprintf(stdout, fmt, ap);
}
}

// ------------------------------------------------------------------ helpers
static std::vector<uint8_t> read_file(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { fprintf(stderr, "[tb] cannot open %s\n", p.c_str()); exit(1); }
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::string plusarg(const char *name, const char *def = "") {
  const char *v = ctx->commandArgsPlusMatch(name);
  if (!v || !*v) return def;
  const char *eq = strchr(v, '=');
  return eq ? std::string(eq + 1) : std::string(def);
}

static void reset() {
  top->sys_rst_ni = 0;
  top->dla_rst_ni = 0;
  for (int i = 0; i < 20; i++) tick_sys();
  top->sys_rst_ni = 1;
  for (int i = 0; i < 4; i++) tick_sys();
  top->dla_rst_ni = 1;
  for (int i = 0; i < 50; i++) tick_sys();
}

int main(int argc, char **argv) {
  ctx = new VerilatedContext;
  ctx->commandArgs(argc, argv);
  top = new Vnvdla_subsystem{ctx};
  std::string image = plusarg("image"), frame = plusarg("frame"), json = plusarg("json");
  std::string net_name = plusarg("net"), in_file = plusarg("in"), outdir = plusarg("outdir", ".");
  log_level = atoi(plusarg("log", "1").c_str());
  use_obi_port = plusarg("obi", "0") == "1";
  double sys_mhz = atof(plusarg("sys_mhz", "15").c_str()), dla_mhz = atof(plusarg("dla_mhz", "100").c_str());
  sys_half = (uint64_t)(500000.0 / sys_mhz);
  dla_half = (uint64_t)(500000.0 / dla_mhz);
#if VM_TRACE
  if (plusarg("trace", "0") == "1") {
    ctx->traceEverOn(true);
    tfp = new VerilatedFstC;
    top->trace(tfp, 6);
    tfp->open("nvdla_ss.fst");
  }
#endif
  mem_scope = svGetScopeFromName("TOP.nvdla_subsystem.i_mem");
  if (!mem_scope) { fprintf(stderr, "[tb] dla_mem scope not found\n"); return 1; }
  top->sys_clk_i = 0;
  top->dla_clk_i = 0;
  top->reg_valid_i = 0;
  top->obi_req_i = 0;
  eval_dump();
  reset();

  // ---- smoke test of the CPU (OBI/CDC) path + CSB path
  obi_xfer(true, DLA_SCRATCH_BASE, 0xA5A55A5Au, 0xF);
  obi_xfer(true, DLA_SCRATCH_BASE + 4, 0x01234567u, 0x3);
  uint32_t r0 = obi_xfer(false, DLA_SCRATCH_BASE, 0, 0xF), r1 = obi_xfer(false, DLA_SCRATCH_BASE + 4, 0, 0xF);
  uint32_t hwver = reg_xfer(false, 0x0000, 0);  // NVDLA_GLB_S_NVDLA_HW_VERSION_0
  printf("[tb] OBI path: %08x %08x (expect a5a55a5a xxxx4567)  NVDLA HW version reg: 0x%08x\n", r0, r1, hwver);
  if (r0 != 0xA5A55A5Au || (r1 & 0xFFFF) != 0x4567) { fprintf(stderr, "[tb] OBI path FAILED\n"); return 1; }

  // ---- preload the packed network image (what GDB `load` does on the FPGA)
  std::vector<uint8_t> img = read_file(image);
  mem_wr(DLA_MEM_BASE, img.data(), (uint32_t)img.size());
  printf("[tb] loaded %zu bytes of dla_image at 0x%08x\n", img.size(), DLA_MEM_BASE);

  if (nvdla_bm_init()) { fprintf(stderr, "[tb] nvdla_bm_init failed\n"); return 1; }

  if (!net_name.empty()) {
    // ---------------- single network test
    const nvdla_net_t *net = nullptr;
    for (int i = 0; i < DLA_NUM_NETS; i++)
      if (net_name == dla_nets[i].name) net = &dla_nets[i];
    if (!net) { fprintf(stderr, "[tb] unknown net %s\n", net_name.c_str()); return 1; }
    std::vector<uint8_t> in = read_file(in_file);
    const nvdla_tensor_t *ti = nvdla_bm_input(net, 0);
    mem_wr(ti->addr, in.data(), (uint32_t)std::min<size_t>(in.size(), ti->size));
    uint64_t c0 = dla_cycles;
    int rc = nvdla_bm_run(net);
    printf("[tb] %s rc=%d dla_cycles=%llu irqs=%u\n", net->name, rc, (unsigned long long)(dla_cycles - c0),
           nvdla_bm_last_stats()->irqs);
    for (int i = 0; i < net->num_tensors; i++) {
      const nvdla_tensor_t *t = &net->tensors[i];
      if (t->kind != NVDLA_TENSOR_OUTPUT) continue;
      std::vector<uint8_t> o(t->size);
      mem_rd(t->addr, o.data(), t->size);
      std::string p = outdir + "/" + net->name + "." + t->name + ".bin";
      std::ofstream(p, std::ios::binary).write((const char *)o.data(), o.size());
      printf("[tb]   output %-8s -> %s\n", t->name, p.c_str());
    }
    return rc ? 1 : 0;
  }

  // ---------------- full MTCNN application
  std::vector<uint8_t> fr = read_file(frame);
  if (fr.size() != (size_t)DLA_FRAME_W * DLA_FRAME_H * 3) {
    fprintf(stderr, "[tb] frame must be %dx%d RGB raw\n", DLA_FRAME_W, DLA_FRAME_H);
    return 1;
  }
  mem_wr(DLA_BUF_FRAME_ADDR, fr.data(), (uint32_t)fr.size());  // like the FPGA: frame in tensor memory
  static mtcnn_face_t faces[8];
  mtcnn_stats_t st;
  int n = mtcnn_detect(fr.data(), DLA_FRAME_H, DLA_FRAME_W, faces, 8, &st);
  printf("[tb] faces: %d   (pnet boxes %u, rnet in %u -> %u, onet in %u)\n", n, st.pnet_boxes, st.rnet_in,
         st.rnet_boxes, st.onet_in);
  printf("[tb] NVDLA cycles: pnet %llu  rnet %llu  onet %llu (incl. CPU work in sim time)\n",
         (unsigned long long)st.t_pnet_dla, (unsigned long long)st.t_rnet, (unsigned long long)st.t_onet);
  FILE *jf = json.empty() ? nullptr : fopen(json.c_str(), "w");
  if (jf) fprintf(jf, "{\"faces\": [");
  for (int i = 0; i < n; i++) {
    const mtcnn_box_t &b = faces[i].box;
    printf("[tb]   face %d: (%.1f, %.1f)-(%.1f, %.1f) score %.4f\n", i, b.x1, b.y1, b.x2, b.y2, b.score);
    if (jf) {
      fprintf(jf, "%s{\"box\": [%.3f, %.3f, %.3f, %.3f, %.5f], \"pts\": [", i ? ", " : "", b.x1, b.y1, b.x2, b.y2,
              b.score);
      for (int k = 0; k < 10; k++) fprintf(jf, "%s%.3f", k ? ", " : "", faces[i].pts[k]);
      fprintf(jf, "]}");
    }
  }
  if (jf) {
    fprintf(jf, "], \"stats\": {\"pnet_boxes\": %u, \"rnet_in\": %u, \"rnet_boxes\": %u, \"onet_in\": %u, "
                "\"t_pnet_dla\": %llu, \"t_rnet\": %llu, \"t_onet\": %llu, \"t_total\": %llu}}\n",
            st.pnet_boxes, st.rnet_in, st.rnet_boxes, st.onet_in, (unsigned long long)st.t_pnet_dla,
            (unsigned long long)st.t_rnet, (unsigned long long)st.t_onet, (unsigned long long)st.t_total);
    fclose(jf);
  }
  printf("[tb] simulated %llu sys cycles, %llu dla cycles\n", (unsigned long long)sys_cycles,
         (unsigned long long)dla_cycles);
#if VM_TRACE
  if (tfp) tfp->close();
#endif
  top->final();
  delete top;
  return 0;
}
