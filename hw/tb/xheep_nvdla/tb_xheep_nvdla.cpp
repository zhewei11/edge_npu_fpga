// Copyright 2026 edge_npu_fpga contributors
// SPDX-License-Identifier: Apache-2.0
//
// Full-SoC Verilator testbench: X-HEEP (cv32e40p running the RISC-V build of the app)
// + NVDLA nv_small. What the FPGA flow does with JTAG/GDB is done here by back-door:
//
//   Vtb_xheep_nvdla +elf=app.elf +image=dla_image.bin
//                   [+load=file@hexaddr ...]       extra blobs in tensor memory (frame, input)
//                   [+dump=hexaddr:size:file ...]  tensor memory dumps after exit
//                   [+max_cycles=N] [+sys_mhz=15] [+dla_mhz=100] [+trace=1]
//
// The program image (ELF PT_LOAD segments) goes into X-HEEP SRAM through tb_sram_write,
// tensor-memory content through dla_mem_write64; then the bootrom's exit loop is released
// (like X-HEEP's own testbench) and the simulation runs until exit_valid.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "Vtb_xheep_nvdla.h"
#include "Vtb_xheep_nvdla__Dpi.h"
#include "svdpi.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_fst_c.h"
static VerilatedFstC *tfp = nullptr;
#endif

static VerilatedContext *ctx;
static Vtb_xheep_nvdla *top;
static uint64_t t_now = 0, sys_half = 33333, dla_half = 5000;  // ps
static uint64_t next_sys = 0, next_dla = 0, sys_cycles = 0, dla_cycles = 0;
static svScope top_scope, mem_scope;
static const uint32_t DLA_BASE = 0xC0000000u, DLA_SIZE = 2u << 20;

static void step_edge() {
  uint64_t t = next_sys < next_dla ? next_sys : next_dla;
  t_now = t;
  ctx->time(t_now);
  if (next_sys == t) {
    top->clk_i = !top->clk_i;
    if (top->clk_i) sys_cycles++;
    next_sys += sys_half;
  }
  if (next_dla == t) {
    top->dla_clk_i = !top->dla_clk_i;
    if (top->dla_clk_i) dla_cycles++;
    next_dla += dla_half;
  }
  top->eval();
#if VM_TRACE
  if (tfp) tfp->dump(t_now);
#endif
}

static void run_sys_cycles(uint64_t n) {
  uint64_t end = sys_cycles + n;
  while (sys_cycles < end) step_edge();
}

static std::vector<uint8_t> read_file(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { fprintf(stderr, "[tb] cannot open %s\n", p.c_str()); exit(1); }
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ------------------------------------------------------------------ tensor memory back-door
static void dla_wr(uint32_t addr, const uint8_t *src, uint32_t len) {
  if (addr < DLA_BASE || addr - DLA_BASE + len > DLA_SIZE) {
    fprintf(stderr, "[tb] tensor memory write 0x%08x+%u out of range\n", addr, len);
    exit(1);
  }
  svSetScope(mem_scope);
  while (len) {
    uint32_t w = (addr - DLA_BASE) >> 3, o = addr & 7, n = 8 - o < len ? 8 - o : len;
    uint64_t v = (o || n < 8) ? dla_mem_read64(w) : 0;
    for (uint32_t i = 0; i < n; i++) {
      v &= ~(0xFFull << (8 * (o + i)));
      v |= (uint64_t)src[i] << (8 * (o + i));
    }
    dla_mem_write64(w, v);
    addr += n; src += n; len -= n;
  }
}

static void dla_rd(uint32_t addr, uint8_t *dst, uint32_t len) {
  svSetScope(mem_scope);
  while (len) {
    uint64_t v = dla_mem_read64((addr - DLA_BASE) >> 3);
    uint32_t o = addr & 7, n = 8 - o < len ? 8 - o : len;
    for (uint32_t i = 0; i < n; i++) dst[i] = (uint8_t)(v >> (8 * (o + i)));
    addr += n; dst += n; len -= n;
  }
}

// ------------------------------------------------------------------ ELF32 loader
#pragma pack(push, 1)
struct Elf32Ehdr {
  uint8_t ident[16];
  uint16_t type, machine;
  uint32_t version, entry, phoff, shoff, flags;
  uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
};
struct Elf32Phdr {
  uint32_t type, offset, vaddr, paddr, filesz, memsz, flags, align;
};
#pragma pack(pop)

static void load_elf(const std::string &path) {
  std::vector<uint8_t> f = read_file(path);
  const Elf32Ehdr *eh = (const Elf32Ehdr *)f.data();
  if (f.size() < sizeof(Elf32Ehdr) || memcmp(eh->ident, "\x7f" "ELF", 4) || eh->ident[4] != 1 || eh->machine != 243) {
    fprintf(stderr, "[tb] %s is not an RV32 ELF\n", path.c_str());
    exit(1);
  }
  for (int i = 0; i < eh->phnum; i++) {
    const Elf32Phdr *ph = (const Elf32Phdr *)(f.data() + eh->phoff + i * eh->phentsize);
    if (ph->type != 1 || ph->filesz == 0) continue;  // PT_LOAD with content
    const uint8_t *src = f.data() + ph->offset;
    uint32_t a = ph->paddr;
    if (a >= DLA_BASE) {
      dla_wr(a, src, ph->filesz);
    } else {
      svSetScope(top_scope);
      for (uint32_t o = 0; o < ph->filesz; o += 4) {
        uint32_t w = 0;
        for (uint32_t k = 0; k < 4 && o + k < ph->filesz; k++) w |= (uint32_t)src[o + k] << (8 * k);
        tb_sram_write(a + o, w);
      }
    }
    printf("[tb] ELF segment 0x%08x  %6u bytes\n", a, ph->filesz);
  }
}

int main(int argc, char **argv) {
  ctx = new VerilatedContext;
  ctx->commandArgs(argc, argv);
  top = new Vtb_xheep_nvdla{ctx};

  auto arg = [&](const char *name, const char *def) -> std::string {
    const char *v = ctx->commandArgsPlusMatch(name);
    if (!v || !*v) return def;
    const char *eq = strchr(v, '=');
    return eq ? std::string(eq + 1) : std::string(def);
  };
  auto all_args = [&](const char *prefix) {
    std::vector<std::string> r;
    std::string p = std::string("+") + prefix + "=";
    for (int i = 1; i < argc; i++)
      if (!strncmp(argv[i], p.c_str(), p.size())) r.push_back(argv[i] + p.size());
    return r;
  };

  double sys_mhz = atof(arg("sys_mhz", "15").c_str()), dla_mhz = atof(arg("dla_mhz", "100").c_str());
  sys_half = (uint64_t)(500000.0 / sys_mhz);
  dla_half = (uint64_t)(500000.0 / dla_mhz);
  uint64_t max_cycles = strtoull(arg("max_cycles", "200000000").c_str(), nullptr, 0);
#if VM_TRACE
  if (arg("trace", "0") == "1") {
    ctx->traceEverOn(true);
    tfp = new VerilatedFstC;
    top->trace(tfp, 8);
    tfp->open("xheep_nvdla.fst");
  }
#endif
  top_scope = svGetScopeFromName("TOP.tb_xheep_nvdla");
  mem_scope = svGetScopeFromName("TOP.tb_xheep_nvdla.i_nvdla.i_nvdla_ss.i_mem");
  if (!top_scope || !mem_scope) { fprintf(stderr, "[tb] DPI scopes not found\n"); return 1; }

  top->clk_i = 0;
  top->dla_clk_i = 0;
  top->rst_ni = 1;
  top->eval();
  run_sys_cycles(5);
  top->rst_ni = 0;
  run_sys_cycles(40);
  top->rst_ni = 1;
  run_sys_cycles(40);
  printf("[tb] reset released (sys %.1f MHz, dla %.1f MHz)\n", sys_mhz, dla_mhz);

  std::string image = arg("image", "");
  if (!image.empty()) {
    std::vector<uint8_t> img = read_file(image);
    dla_wr(DLA_BASE, img.data(), (uint32_t)img.size());
    printf("[tb] dla_image %zu bytes @ 0x%08x\n", img.size(), DLA_BASE);
  }
  for (const std::string &l : all_args("load")) {
    size_t at = l.rfind('@');
    std::vector<uint8_t> d = read_file(l.substr(0, at));
    uint32_t a = (uint32_t)strtoul(l.substr(at + 1).c_str(), nullptr, 16);
    dla_wr(a, d.data(), (uint32_t)d.size());
    printf("[tb] %s (%zu bytes) @ 0x%08x\n", l.substr(0, at).c_str(), d.size(), a);
  }
  load_elf(arg("elf", ""));
  svSetScope(top_scope);
  tb_set_exit_loop();
  printf("[tb] program loaded, bootrom released\n");
  fflush(stdout);

  uint64_t c0 = sys_cycles, d0 = dla_cycles;
  while (!top->exit_valid_o && sys_cycles - c0 < max_cycles) run_sys_cycles(100);
  bool done = top->exit_valid_o;
  printf("\n[tb] %s after %llu sys cycles / %llu dla cycles%s\n", done ? "program exited" : "TIMEOUT",
         (unsigned long long)(sys_cycles - c0), (unsigned long long)(dla_cycles - d0),
         top->dla_dbb_err_o ? "  (DBB protocol error flagged!)" : "");

  for (const std::string &d : all_args("dump")) {
    char file[1024] = {0};
    unsigned a = 0, n = 0;
    if (sscanf(d.c_str(), "%x:%u:%1023s", &a, &n, file) != 3) continue;
    std::vector<uint8_t> buf(n);
    dla_rd(a, buf.data(), n);
    std::ofstream(file, std::ios::binary).write((const char *)buf.data(), n);
    printf("[tb] dump 0x%08x %u bytes -> %s\n", a, n, file);
  }
#if VM_TRACE
  if (tfp) tfp->close();
#endif
  int rc = done ? (int)top->exit_value_o : 2;
  printf("[tb] exit value %d\n", rc);
  top->final();
  delete top;
  return rc;
}
