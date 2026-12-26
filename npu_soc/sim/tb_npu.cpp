// SPDX-License-Identifier: Apache-2.0
// Randomised bit-exact test: driver (npu.c) + RTL (npu_core, npu_tcm) against TFLite Micro's own
// reference kernels. After every operation the WHOLE memory is compared, so stray writes are caught.
//   tb_npu <seed> <tests>
// With -DNPU_COP: the same operations on the stand-alone coprocessor (npu_cop.c, npu_cop.v), all tensors in DRAM.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#ifdef NPU_COP
#define COP_HOOKS
#define COP_OWN_MAP
#include "cop_model.h"
#else
#include "Vtb_npu_top.h"
#include "Vtb_npu_top___024root.h"
#include "verilated.h"
#endif
#include "npu.h"
#ifdef NPU_COP
extern "C" {
#include "npu_cop.h"
}
#endif
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/conv.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/pooling.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/transpose_conv.h"
#include "tensorflow/lite/micro/kernels/internal/reference/prelu.h"
#include "tensorflow/lite/micro/kernels/internal/reference/requantize.h"
#include "tensorflow/lite/micro/kernels/internal/reference/resize_bilinear.h"
using namespace tflite::micro;
using tflite::micro::RuntimeShape;

static const int MEM = 256 * 1024;
static uint8_t shadow[MEM + 64];          // expected memory; tensors live here on the C++ side
[[noreturn]] static void refused(int line) { printf("tb_npu.cpp:%d: the driver refused an operator\n", line); fflush(stdout); exit(2); }
static std::mt19937 rng;
static int R(int lo, int hi) { return int(unsigned(lo) + unsigned(rng() % (unsigned(hi) - unsigned(lo) + 1u))); }

#ifdef NPU_COP
alignas(16) static uint8_t dram[MEM + 64];                 // what the NPU sees
static uint8_t sent[MEM];
static void upload() { memcpy(dram, shadow, MEM); memcpy(sent, shadow, MEM); cop_limits(uint32_t(cop->rng())); }
static void host_writes() { for (int i = 0; i < MEM; i++) if (shadow[i] != sent[i]) dram[i] = shadow[i]; }   // what the driver itself wrote
extern "C" { uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64]; }
extern "C" int cop_map(const void *p, uint32_t *region, uint64_t *offset) {
  const auto d = (const uint8_t *)p - shadow;
  *region = 0; *offset = (uint64_t)(d >= 0 && d < MEM ? dram + d : (const uint8_t *)p); return 0;
}
static int check(const char *what) {
  int bad = 0;
  for (int i = 0; i < MEM; i++) if (dram[i] != shadow[i]) { if (bad++ < 4) printf("  %s: [%06x] rtl %d expected %d\n", what, i, int8_t(dram[i]), int8_t(shadow[i])); }
  return bad;
}
static void reset(int seed) { cop_open(seed % 2, unsigned(seed)); }
#else
static Vtb_npu_top *top;
static void tick() { top->clk = 0; top->eval(); top->clk = 1; top->eval(); }

static uint8_t *bank(int i) {
  auto *r = top->rootp;
  #define B(n) case n: return &r->tb_npu_top__DOT__i_mem__DOT__g_bank__BRA__##n##__KET____DOT__i_ram__DOT__mem[0];
  switch (i) { B(0) B(1) B(2) B(3) B(4) B(5) B(6) B(7) }
  #undef B
  return nullptr;
}
static void upload() { for (int b = 0; b < 8; b++) { uint8_t *m = bank(b); for (int i = 0; i < MEM / 8; i++) m[i] = shadow[i * 8 + b]; } }

extern "C" void npu_wr(uint32_t reg, uint32_t v) { top->reg_we = 1; top->reg_addr = reg; top->reg_wdata = v; tick(); top->reg_we = 0; }
extern "C" uint32_t npu_rd(uint32_t reg) { top->reg_addr = reg; tick(); top->eval(); return top->reg_rdata; }
extern "C" int npu_addr(const void *p, uint32_t *a) {
  auto d = (const uint8_t *)p - shadow;
  if (d < 0 || d >= MEM) return -1;
  *a = uint32_t(d); return 0;
}
extern "C" { uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64]; int npu_dma_start(void *, const void *, uint32_t) { return -1; } int npu_dma_store(void *, const void *, uint32_t) { return -1; } void npu_dma_wait(void) {} }
extern "C" void npu_wait(void) {
  int irq = 0, n = 0;
  do { tick(); irq += top->irq_o; if (++n > 20000000) { printf("TIMEOUT\n"); refused(__LINE__); } } while (top->busy_o);
  tick(); irq += top->irq_o;
  if (irq != 1) { printf("irq count %d\n", irq); refused(__LINE__); }
}

static int check(const char *what) {
  int bad = 0;
  uint8_t *m[8]; for (int b = 0; b < 8; b++) m[b] = bank(b);
  for (int i = 0; i < MEM; i++) if (m[i & 7][i >> 3] != shadow[i]) { if (bad++ < 4) printf("  %s: [%06x] rtl %d expected %d\n", what, i, int8_t(m[i & 7][i >> 3]), int8_t(shadow[i])); }
  return bad;
}

static void host_writes() {}
static void reset(int) { top = new Vtb_npu_top; top->rst = 1; for (int i = 0; i < 5; i++) tick(); top->rst = 0; tick(); }
#endif

static int heap;                            // bump allocator with random misalignment
static void areset() { heap = R(0, 40); for (int i = 0; i < MEM; i += 4) { uint32_t v = rng(); memcpy(shadow + i, &v, 4); } }
template <class T = int8_t> static T *alloc(int n, int align = 1) {
  heap = (heap + R(0, 9) + align - 1) / align * align;
  T *p = (T *)(shadow + heap); heap += n * int(sizeof(T));
  if (heap > MEM) { printf("test too big\n"); refused(__LINE__); }
  return p;
}
// The driver may leave an operator to the CPU only if the weights of one kernel row (or of a depthwise kernel) do not fit the weight buffer.
static char now[200];                       // the operator under test, for the message
static bool refused([[maybe_unused]] int k_w, [[maybe_unused]] int in_c, [[maybe_unused]] int k_dw) {
#ifdef NPU_COP
  if (k_w * ((in_c + CFG_N - 1) / CFG_N) > std::min(1 << CFG_WAW, CFG_KB * 1024 / (4 * CFG_N * CFG_N)) || k_dw > 1 << CFG_WAW) return true;
#endif
  printf("driver refused %s\n", now); refused(__LINE__);
}
static int32_t rmult() { const int k = R(0, 30); return k > 2 ? int32_t((1u << 30) + (rng() & 0x3fffffff)) : k == 2 ? 0 : k ? 1 << 30 : 0x7fffffff; }      // 0: a filter without weights
static void ract(int &lo, int &hi) { lo = R(0, 2) ? -128 : R(-128, 0); hi = R(0, 2) ? 127 : R(1, 127); }

static RuntimeShape shape(int a, int b, int c, int d) { const int32_t v[4] = {a, b, c, d}; return RuntimeShape(4, v); }

static std::map<std::string, std::pair<uint64_t, uint64_t>> perf;   // op -> (MAC, cycles)

static std::string conv_like(int kind) {
  npu_conv_t c = {};
  bool big = R(0, 9) == 0;
  c.k_h = R(1, 5); c.k_w = R(1, 5); if (R(0, 1)) c.k_h = c.k_w = R(0, 1) ? 1 : 3;
  c.s_h = R(1, 3); c.s_w = R(1, 3);
  c.in_c = big ? R(60, 140) : R(1, 40);
  c.out_c = kind ? c.in_c : big ? R(60, 140) : R(1, 40);
  if (kind == 0 && big) { c.k_h = R(1, 3); c.k_w = R(1, 3); }
#ifdef NPU_COP
  if (kind == 0 && R(0, 40) == 0) { c.k_h = R(4, 9); c.k_w = R(4, 9); c.in_c = R(100, 250); c.out_c = R(1, 12); }   // larger than the weight buffer
#endif
  c.in_h = R(1, 9); c.in_w = R(1, 9);
#ifdef NPU_COP
  const bool wide = R(0, 19) == 0;                        // more columns than an engine counts, or nearly so
  if (wide) c.in_h = R(1, 5), c.in_w = R(4000, 13000), c.in_c = R(1, 3), c.out_c = kind ? c.in_c : R(1, 3), c.k_h = R(1, 4), c.k_w = R(1, 9), c.s_h = R(1, 2);
#else
  constexpr bool wide = false;
#endif
  c.pad_t = R(0, c.k_h - 1); c.pad_l = R(0, c.k_w - 1);
  int pb = R(0, c.k_h - 1), pr = R(0, c.k_w - 1);
  c.out_h = (c.in_h + c.pad_t + pb - c.k_h) / c.s_h + 1; c.out_w = (c.in_w + c.pad_l + pr - c.k_w) / c.s_w + 1;
  if (c.in_h + c.pad_t + pb < c.k_h || c.in_w + c.pad_l + pr < c.k_w) return "";
  if (kind && !wide && R(0, 9) == 0) {                    // tall and wide kernels, with and without the pixel registers of npu_cop
    c.in_c = c.out_c = R(1, 20), c.k_h = R(1, 40), c.k_w = R(1, 12), c.pad_t = R(0, 3) % c.k_h, c.pad_l = R(0, 3) % c.k_w;
    c.in_h = R(c.k_h, c.k_h + 6), c.in_w = R(c.k_w, c.k_w + 6), c.out_h = (c.in_h + c.pad_t - c.k_h) / c.s_h + 1, c.out_w = (c.in_w + c.pad_l - c.k_w) / c.s_w + 1;
  }
  int dh = 1, dw = 1;
#ifdef NPU_COP
  if (wide && kind < 2 && R(0, 1)) {
    dh = R(1, 2), dw = R(1, 70);
    if (c.in_h + c.pad_t + pb < (c.k_h - 1) * dh + 1) dh = 1;
    c.out_h = (c.in_h + c.pad_t + pb - (c.k_h - 1) * dh - 1) / c.s_h + 1, c.out_w = (c.in_w + c.pad_l + pr - (c.k_w - 1) * dw - 1) / c.s_w + 1, c.dil_h = dh, c.dil_w = dw;
  }
  if (c.in_h * c.in_w * c.in_c + c.out_h * c.out_w * c.out_c > 160000) return "";
  if (!wide && kind < 2 && R(0, 1)) {                         // dilation; half of them time series, some with long kernels
    const bool line = R(0, 1);
    dh = R(1, 6), dw = R(1, 6), c.k_h = R(1, 4), c.k_w = R(1, 4), c.s_h = R(0, 4) ? 1 : R(1, 3), c.s_w = R(0, 4) ? 1 : R(1, 3);
    c.in_h = R(1, 26), c.in_w = R(1, 26), c.in_c = R(1, 24), c.out_c = kind ? c.in_c : R(1, 24);
    if (line) c.in_w = c.k_w = c.s_w = dw = 1, c.k_h = R(0, 1) ? R(1, 4) : R(5, 40), dh = R(0, 2) ? 1 << R(0, 5) : R(1, 40), c.in_h = R(1, 300);
    if (line && R(0, 5) == 0) c.in_h = R(4000, 9000), c.in_c = R(1, 3), c.out_c = kind ? c.in_c : R(1, 9), c.s_h = R(1, 9);
    c.pad_t = R(0, 1) ? 0 : R(0, (c.k_h - 1) * dh), c.pad_l = R(0, 1) ? 0 : R(0, (c.k_w - 1) * dw);
    const int eh = (c.k_h - 1) * dh + 1, ew = (c.k_w - 1) * dw + 1, ph = c.in_h + c.pad_t + (R(0, 1) ? 0 : R(0, eh - 1)), pw = c.in_w + c.pad_l + (R(0, 1) ? 0 : R(0, ew - 1));
    if (ph < eh || pw < ew) return "";
    c.out_h = (ph - eh) / c.s_h + 1, c.out_w = (pw - ew) / c.s_w + 1;
    if (c.out_w * c.out_h * c.out_c > 60000) return "";
    if (line && R(0, 1)) std::swap(c.in_h, c.in_w), std::swap(c.k_h, c.k_w), std::swap(c.s_h, c.s_w), std::swap(c.pad_t, c.pad_l), std::swap(c.out_h, c.out_w), std::swap(dh, dw);
    c.dil_h = dh, c.dil_w = dw;
  }
#endif
  c.in_off = R(-127, 128); c.out_off = R(-128, 127);
  int lo, hi; ract(lo, hi); c.act_min = lo; c.act_max = hi;
  areset();
  const int nw = (kind == 0 ? c.out_c : 1) * c.k_h * c.k_w * c.in_c;
  int8_t *in = alloc(c.in_h * c.in_w * c.in_c), *w = alloc(nw);
  int32_t *bias = alloc<int32_t>(c.out_c, 4), *mult = alloc<int32_t>(c.out_c, 4), *shift = alloc<int32_t>(c.out_c, 4);
  int8_t *out = alloc(c.out_h * c.out_w * c.out_c);
  if (R(0, 15) == 0) memset(in, R(0, 1) ? 0x80 : 0x7f, c.in_h * c.in_w * c.in_c), memset(w, R(0, 1) ? 0x80 : 0x7f, nw);
  for (int i = 0; i < nw; i++) if (w[i] == -128) w[i] = -127;
  int lg = 0; while ((1 << lg) < c.k_h * c.k_w * (kind ? 1 : c.in_c)) lg++;
  const int most = R(0, 9) ? 17 : 30;                     // bits of the bias; larger outputs than inputs (shift > 0) only as far as TFLite's own arithmetic goes
  for (int i = 0; i < c.out_c; i++) { bias[i] = R(-(1 << most), 1 << most); mult[i] = rmult(); shift[i] = R(0, 20) ? -R(5, 8 + lg) : std::min(R(-31, 7), 29 - std::max(15 + lg, most)); }
  c.in = in; c.weights = w; c.out = out; c.bias = R(0, 4) ? bias : nullptr; c.mult = mult; c.shift = shift;
  snprintf(now, sizeof now, "kind %d in %dx%dx%d out %dx%dx%d k %dx%d s %dx%d pad %d,%d", kind, c.in_h, c.in_w, c.in_c, c.out_h, c.out_w, c.out_c, c.k_h, c.k_w, c.s_h, c.s_w, c.pad_t, c.pad_l);
#ifdef NPU_COP
  const int row = c.in_w * c.in_c;
  if (kind < 2 && c.k_h * c.k_w * c.in_c < 500 && heap + (c.in_h + (wide ? 3 : 20)) * row < MEM - 100 && R(0, 3) == 0) {       // the input in a ring
    c.ring = c.in_h + R(0, wide ? 2 : 9), c.ring_at = R(0, c.ring - 1);
    int8_t *ring = alloc(c.ring * row);
    for (int y = 0; y < c.in_h; y++) memcpy(ring + (c.ring_at + y) % c.ring * row, in + y * row, row);
    c.in = ring;
    snprintf(now + strlen(now), sizeof now - strlen(now), " ring %d at %d", c.ring, c.ring_at);
  }
  const int pins = kind < 2 && !R(0, 5) ? R(1, 15) : 0;    // some of the constants already on the chip
  uint8_t *const p0 = (uint8_t *)(pins & 1 ? w : (int8_t *)(pins & 2 ? bias : mult)), *const p1 = (uint8_t *)(pins & 8 ? shift + c.out_c : pins & 4 ? mult + c.out_c : pins & 2 ? bias + c.out_c : (int32_t *)(w + nw));
  upload();
  if (pins && p1 > p0 && npu_pin(p0, uint32_t(p1 - p0))) npu_pin(0, 0);
#else
  upload();
#endif
  uint32_t t0 = npu_busy_cycles;
  int rc = kind == 0 ? npu_conv(&c) : kind == 1 ? npu_dwconv(&c) : npu_maxpool(&c);
#ifdef NPU_COP
  if (pins) npu_pin(0, 0);
  if (rc && c.ring && c.k_h * c.k_w * ((c.in_c + CFG_N - 1) / CFG_N) > std::min(1 << CFG_WAW, CFG_KB * 1024 / (8 * CFG_N * CFG_N))) return "";     // needs split(), which has no rings
#endif
  if (rc && refused(kind == 0 ? c.k_w : 0, c.in_c, kind == 1 && (c.k_w > 8 || c.k_h * std::min(dw, c.out_w) > 32 || (dw > 1 && c.s_w > 1)) ? c.k_h * c.k_w : 0)) return "";
  host_writes();
  const RuntimeShape is = shape(1, c.in_h, c.in_w, c.in_c), os = shape(1, c.out_h, c.out_w, c.out_c);
  const RuntimeShape ws = shape(kind == 0 ? c.out_c : 1, c.k_h, c.k_w, c.in_c), bs(1, &c.out_c);
  std::vector<int8_t> ref(c.out_h * c.out_w * c.out_c);
  if (kind == 0) {
    ConvParams p = {}; p.input_offset = c.in_off; p.output_offset = c.out_off; p.stride_height = c.s_h; p.stride_width = c.s_w;
    p.dilation_height_factor = dh; p.dilation_width_factor = dw; p.padding_values.height = c.pad_t; p.padding_values.width = c.pad_l;
    p.quantized_activation_min = lo; p.quantized_activation_max = hi;
    reference_integer_ops::ConvPerChannel(p, mult, shift, is, in, ws, w, bs, c.bias, os, ref.data());
  } else if (kind == 1) {
    DepthwiseParams p = {}; p.input_offset = c.in_off; p.output_offset = c.out_off; p.stride_height = c.s_h; p.stride_width = c.s_w;
    p.dilation_height_factor = dh; p.dilation_width_factor = dw; p.depth_multiplier = 1; p.padding_values.height = c.pad_t; p.padding_values.width = c.pad_l;
    p.quantized_activation_min = lo; p.quantized_activation_max = hi;
    reference_integer_ops::DepthwiseConvPerChannel(p, mult, shift, is, in, ws, w, bs, c.bias, os, ref.data());
  } else {
    PoolParams p = {}; p.filter_height = c.k_h; p.filter_width = c.k_w; p.stride_height = c.s_h; p.stride_width = c.s_w;
    p.padding_values.height = c.pad_t; p.padding_values.width = c.pad_l; p.quantized_activation_min = lo; p.quantized_activation_max = hi;
    reference_integer_ops::MaxPool(p, is, in, os, ref.data());
  }
  memcpy(out, ref.data(), ref.size());
  const char *nm[] = {"conv", "dwconv", "maxpool"};
  auto &pf = perf[nm[kind]]; pf.first += uint64_t(ref.size()) * c.k_h * c.k_w * (kind ? 1 : c.in_c); pf.second += npu_busy_cycles - t0;
  char s[200]; snprintf(s, sizeof s, "%s in %dx%dx%d out %dx%dx%d k %dx%d s %dx%d pad %d,%d bias %d dilation %d,%d ring %d at %d", dh * dw > 1 ? kind ? "dil-dw" : "dil-conv" : nm[kind], c.in_h, c.in_w, c.in_c, c.out_h, c.out_w,
                        c.out_c, c.k_h, c.k_w, c.s_h, c.s_w, c.pad_t, c.pad_l, c.bias != nullptr, dh, dw, c.ring, c.ring_at);
  return s;
}

#ifdef NPU_COP
static std::string transposed() {           // TRANSPOSE_CONV; every other one a time series
  npu_conv_t c = {};
  const bool line = R(0, 1);
  c.up_h = R(1, 4), c.up_w = R(1, 4), c.k_h = R(1, 5), c.k_w = R(1, 5), c.in_h = R(1, 9), c.in_w = R(1, 9), c.in_c = R(1, 40), c.out_c = R(1, 40);
  if (line) c.in_w = c.k_w = c.up_w = 1, c.k_h = R(1, 40), c.up_h = R(1, 20), c.in_h = R(1, 80), c.out_c = R(0, 2) ? R(1, 3) : R(1, 40);
  if (!line && R(0, 5) == 0) c.in_c = R(100, 300), c.out_c = R(40, 80), c.k_h = c.k_w = R(2, 3), c.up_h = c.up_w = 2;
  c.pad_t = R(0, 1) ? 0 : R(0, c.k_h - 1), c.pad_l = R(0, 1) ? 0 : R(0, c.k_w - 1), c.s_h = c.s_w = 1;
  const int fh = std::max((c.in_h - 1) * c.up_h + c.k_h - c.pad_t, 1), fw = std::max((c.in_w - 1) * c.up_w + c.k_w - c.pad_l, 1);
  c.out_h = R(0, 1) ? fh : R(1, fh + 2), c.out_w = line ? 1 : R(0, 1) ? fw : R(1, fw + 2);
  if (line) c.out_w = 1, c.pad_l = 0;
  if (c.out_h * c.out_w * c.out_c > 60000) return "";
  if (line && R(0, 1)) std::swap(c.in_h, c.in_w), std::swap(c.k_h, c.k_w), std::swap(c.up_h, c.up_w), std::swap(c.pad_t, c.pad_l), std::swap(c.out_h, c.out_w);
  int lo, hi, lg = 0; ract(lo, hi); while ((1 << lg) < c.k_h * c.k_w * c.in_c / (c.up_h * c.up_w)) lg++;
  c.in_off = R(-127, 128), c.out_off = R(-128, 127), c.act_min = lo, c.act_max = hi;
  areset();
  const int nw = c.out_c * c.k_h * c.k_w * c.in_c, no = c.out_h * c.out_w * c.out_c;
  if (nw > 150000) return "";
  int8_t *in = alloc(c.in_h * c.in_w * c.in_c), *w = alloc(nw);
  int32_t *bias = alloc<int32_t>(c.out_c, 4), *mult = alloc<int32_t>(c.out_c, 4), *shift = alloc<int32_t>(c.out_c, 4);
  int8_t *out = alloc(no);
  for (int i = 0; i < nw; i++) if (w[i] == -128) w[i] = -127;
  for (int i = 0; i < c.out_c; i++) bias[i] = R(-(1 << 17), 1 << 17), mult[i] = rmult(), shift[i] = -R(5, 8 + lg);
  c.in = in, c.weights = w, c.out = out, c.bias = R(0, 4) ? bias : nullptr, c.mult = mult, c.shift = shift;
  upload();
  snprintf(now, sizeof now, "tconv in %dx%dx%d out %dx%dx%d k %dx%d stride %dx%d pad %d,%d", c.in_h, c.in_w, c.in_c, c.out_h, c.out_w, c.out_c, c.k_h, c.k_w, c.up_h, c.up_w, c.pad_t, c.pad_l);
  const uint32_t t0 = npu_busy_cycles;
  if (npu_conv(&c) && refused((c.k_w + c.up_w - 1) / c.up_w * ((c.k_h + c.up_h - 1) / c.up_h), c.in_c, 0)) return "";
  ConvParams p = {};
  p.input_offset = c.in_off, p.output_offset = c.out_off, p.stride_height = c.up_h, p.stride_width = c.up_w, p.padding_values.height = c.pad_t, p.padding_values.width = c.pad_l;
  p.quantized_activation_min = lo, p.quantized_activation_max = hi;
  std::vector<int8_t> ref(no);
  std::vector<int32_t> scratch(no);
  const RuntimeShape os = shape(1, c.out_h, c.out_w, c.out_c), bs(1, &c.out_c);
  reference_integer_ops::TransposeConv(p, mult, shift, shape(1, c.in_h, c.in_w, c.in_c), in, shape(c.out_c, c.k_h, c.k_w, c.in_c), w, bs, c.bias, os, ref.data(), RuntimeShape(), nullptr, scratch.data());
  memcpy(out, ref.data(), ref.size());
  auto &pf = perf["tconv"]; pf.first += uint64_t(c.in_h * c.in_w) * nw, pf.second += npu_busy_cycles - t0;
  char s[200]; snprintf(s, sizeof s, "tconv in %dx%dx%d out %dx%dx%d k %dx%d stride %dx%d pad %d,%d bias %d", c.in_h, c.in_w, c.in_c, c.out_h, c.out_w, c.out_c, c.k_h, c.k_w, c.up_h, c.up_w, c.pad_t, c.pad_l, c.bias != nullptr);
  return s;
}
#endif

static std::string add_like(int kind) {
  areset();
  int n = R(1, 3) == 1 ? R(1, 20) : R(1, 3000), lo, hi;
  int8_t *a = alloc(n), *b = alloc(n), *o = R(0, 3) ? alloc(n) : a;       // sometimes in place
  std::vector<int8_t> ref(n);
  const RuntimeShape s = shape(1, 1, 1, n);
  char d[120];
  uint32_t t0 = npu_busy_cycles;
  if (kind == 0) {
    ArithmeticParams p = {}; npu_add_t t = {};
    ract(lo, hi);
    p.left_shift = t.left_shift = 20; p.input1_offset = t.a_off = R(-127, 128); p.input2_offset = t.b_off = R(-127, 128);
    p.output_offset = t.out_off = R(-128, 127); p.input1_multiplier = t.a_mult = rmult(); p.input2_multiplier = t.b_mult = rmult();
    p.output_multiplier = t.out_mult = rmult(); p.input1_shift = t.a_shift = -R(0, 6); p.input2_shift = t.b_shift = -R(0, 6);
    p.output_shift = t.out_shift = -R(16, 21); p.quantized_activation_min = t.act_min = lo; p.quantized_activation_max = t.act_max = hi;
    t.a = a; t.b = b; t.out = o; t.len = n;
    upload(); if (npu_add(&t)) refused(__LINE__);
    reference_integer_ops::Add(p, s, a, s, b, s, ref.data());
    snprintf(d, sizeof d, "add n %d", n);
  } else {
    int zi = R(-128, 127), zo = R(-128, 127), sh = R(-6, 3); int32_t m = rmult();
    upload(); if (npu_requant(a, o, n, -zi, zo, m, sh)) refused(__LINE__);
    reference_ops::Requantize(a, n, m, sh, zi, zo, ref.data());
    snprintf(d, sizeof d, "requant n %d shift %d", n, sh);
  }
  memcpy(o, ref.data(), n);
  auto &pf = perf[kind ? "requant" : "add"]; pf.first += n; pf.second += npu_busy_cycles - t0;
  return d;
}

static std::string fc_like() {               // FULLY_CONNECTED: one multiplier for all rows
  areset();
  int ic = R(0, 3) ? R(1, 300) : R(300, 4096);
#ifdef NPU_COP
  if (R(0, 7) == 0) ic = R(1000, 5000) * R(2, 5);          // after a large flatten: more inputs than an engine counts
#endif
  const int batch = R(0, 2) ? 1 : R(2, 5), oc = ic > 1000 ? R(1, std::min(30, 200000 / ic - batch)) : R(1, 200);
  int lo, hi, lg = 0; ract(lo, hi); while ((1 << lg) < ic) lg++;
  int8_t *in = alloc(ic * batch), *w = alloc(ic * oc); int32_t *b = alloc<int32_t>(oc, 4); int8_t *o = alloc(oc * batch);
  for (int i = 0; i < oc; i++) b[i] = R(-(1 << 17), 1 << 17);
  npu_conv_t c = {}; c.in = in; c.weights = w; c.out = o; c.bias = R(0, 3) ? b : nullptr; c.in_h = c.out_h = c.k_h = c.k_w = c.s_h = c.s_w = 1;
  c.in_w = c.out_w = batch; c.in_c = ic; c.out_c = oc; c.in_off = R(-127, 128); c.out_off = R(-128, 127); c.act_min = lo; c.act_max = hi;
  c.u_mult = rmult(); c.u_shift = -R(5, 8 + lg);
  uint32_t t0 = npu_busy_cycles;
  upload(); if (npu_conv(&c) && refused(1, ic, 0)) return "";
  host_writes();                                          // filters larger than the weight buffer: the host adds up
  FullyConnectedParams p = {}; p.input_offset = c.in_off; p.output_offset = c.out_off; p.output_multiplier = c.u_mult; p.output_shift = c.u_shift;
  p.quantized_activation_min = lo; p.quantized_activation_max = hi;
  std::vector<int8_t> ref(oc * batch); const int32_t is[2] = {batch, ic}, ws[2] = {oc, ic}, os[2] = {batch, oc};
  reference_integer_ops::FullyConnected(p, RuntimeShape(2, is), in, RuntimeShape(2, ws), w, RuntimeShape(1, &oc), c.bias, RuntimeShape(2, os), ref.data());
  memcpy(o, ref.data(), ref.size());
  auto &pf = perf["fc"]; pf.first += uint64_t(ic) * oc * batch; pf.second += npu_busy_cycles - t0;
  char d[120]; snprintf(d, sizeof d, "fc in %d out %d batch %d bias %d", ic, oc, batch, c.bias != nullptr); return d;
}

static std::string raw_like(int kind) {      // INT32 results: matvec, weighted sum of rows, window sums
  areset(); char d[120]; uint32_t t0 = npu_busy_cycles;
  if (kind == 0) {
    const int cols = R(0, 3) ? R(1, 300) : R(300, 2000), rows = cols > 300 ? R(1, 60) : R(1, 300), st = cols + R(0, 2) * R(0, 40);
    int8_t *x = alloc(cols), *w = alloc(rows * st); int32_t *o = alloc<int32_t>(rows, R(0, 1) ? 4 : 1);
    upload(); if (npu_matvec(x, w, rows, cols, st, o) && refused(1, cols, 0)) return "";
    std::vector<int32_t> ref(rows); for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) ref[r] += x[c] * w[r * st + c];
    memcpy(o, ref.data(), rows * 4); perf["matvec"].first += uint64_t(rows) * cols; perf["matvec"].second += npu_busy_cycles - t0;
    snprintf(d, sizeof d, "matvec %d x %d stride %d", rows, cols, st);
  } else if (kind == 1) {
    const int rows = R(1, 400), cols = R(1, 80), st = cols + R(0, 60), pad = (rows + 127) / 128 * 128;
    int8_t *v = alloc(pad * st), *w = alloc(pad * 8); int32_t *o = alloc<int32_t>(cols, 4);
    memset(w, 0, pad * 8); for (int r = 0; r < rows; r++) memset(w + r * 8, R(-128, 127), 8);
    upload(); if (npu_wsum(v, rows, cols, st, w, o) && refused(0, 0, rows > 128 ? pad : rows)) return "";
    std::vector<int32_t> ref(cols); for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) ref[c] += v[r * st + c] * w[r * 8];
    memcpy(o, ref.data(), cols * 4); snprintf(d, sizeof d, "wsum %d rows %d cols stride %d", rows, cols, st);
  } else {
    npu_conv_t c = {}; c.in_h = R(1, 12); c.in_w = R(1, 12); c.in_c = c.out_c = R(1, 90); c.k_h = R(1, c.in_h); c.k_w = R(1, c.in_w); c.s_h = R(1, 3); c.s_w = R(1, 3);
#ifdef NPU_COP
    if (R(0, 9) == 0) c.in_h = R(1, 3), c.in_w = R(4000, 9000), c.in_c = c.out_c = R(1, 2), c.k_h = R(1, c.in_h), c.k_w = R(1, 9), c.s_w = R(2, 3);     // more columns than an engine counts
#endif
    c.pad_t = R(0, c.k_h - 1); c.pad_l = R(0, c.k_w - 1);
    c.out_h = (c.in_h + c.pad_t - c.k_h) / c.s_h + 1; c.out_w = (c.in_w + c.pad_l - c.k_w) / c.s_w + 1;
    int8_t *in = alloc(c.in_h * c.in_w * c.in_c); int32_t *o = alloc<int32_t>(c.out_h * c.out_w * c.out_c, 4); c.in = in;
    upload(); if (npu_sumpool(&c, o)) refused(__LINE__);
    std::vector<int32_t> ref(c.out_h * c.out_w * c.out_c);
    for (int y = 0; y < c.out_h; y++) for (int x = 0; x < c.out_w; x++) for (int k = 0; k < c.k_h * c.k_w; k++) {
      int iy = y * c.s_h - c.pad_t + k / c.k_w, ix = x * c.s_w - c.pad_l + k % c.k_w;
      if (iy >= 0 && iy < c.in_h && ix >= 0 && ix < c.in_w) for (int ch = 0; ch < c.in_c; ch++) ref[(y * c.out_w + x) * c.in_c + ch] += in[(iy * c.in_w + ix) * c.in_c + ch];
    }
    memcpy(o, ref.data(), ref.size() * 4); snprintf(d, sizeof d, "sumpool %dx%dx%d k %dx%d", c.in_h, c.in_w, c.in_c, c.k_h, c.k_w);
  }
  return d;
}

static std::string elem_like(int kind) {     // product, table look-up
  areset(); const int n = R(1, 2000); char d[80]; int8_t *a = alloc(n), *b = alloc(n), *o = alloc(n); int32_t *t = alloc<int32_t>(256, 4);
  std::vector<int8_t> ref(n);
#ifdef NPU_COP
  if (kind == 0 && R(0, 1)) {                // slopes per channel
    const int c = R(1, 70), len = c * R(1, R(0, 3) ? 40 : 900), slopes = c * R(1, 60);
    int8_t *x = alloc(len), *s = alloc(slopes), *y = alloc(len); npu_add_t m = {};
    for (int i = c; i < slopes; i++) s[i] = s[i - c];
    m.a = x; m.b = s; m.out = y; m.len = len; m.a_off = R(-127, 128); m.b_off = R(-127, 128); m.out_off = R(-128, 127); m.act_min = -128; m.act_max = 127;
    m.a_mult = rmult(); m.a_shift = R(-6, 1); m.out_mult = rmult(); m.out_shift = R(-12, 1);
    upload(); if (npu_prelu(&m, c, slopes)) refused(__LINE__);
    PreluParams p = {}; p.input_offset = m.a_off; p.alpha_offset = m.b_off; p.output_offset = m.out_off;
    p.output_multiplier_1 = m.a_mult; p.output_shift_1 = m.a_shift; p.output_multiplier_2 = m.out_mult; p.output_shift_2 = m.out_shift;
    std::vector<int8_t> want(len);
    reference_ops::BroadcastPrelu4DSlow(p, shape(1, 1, len / c, c), x, shape(1, 1, 1, c), s, shape(1, 1, len / c, c), want.data());
    memcpy(y, want.data(), len); snprintf(d, sizeof d, "prelu n %d c %d slopes %d", len, c, slopes); return d;
  }
#endif
  if (kind == 0) {
    int lo, hi; ract(lo, hi); npu_add_t m = {}; m.a = a; m.b = b; m.out = o; m.len = n; m.a_off = R(-127, 128); m.b_off = R(-127, 128); m.out_off = R(-128, 127);
    m.out_mult = rmult(); m.out_shift = R(-12, 1); m.act_min = lo; m.act_max = hi;
    ArithmeticParams p = {}; p.input1_offset = m.a_off; p.input2_offset = m.b_off; p.output_offset = m.out_off; p.output_multiplier = m.out_mult; p.output_shift = m.out_shift;
    p.quantized_activation_min = lo; p.quantized_activation_max = hi;
    upload(); if (npu_mul(&m)) refused(__LINE__);
    const RuntimeShape s = shape(1, 1, 1, n); reference_integer_ops::Mul(p, s, a, s, b, s, ref.data()); snprintf(d, sizeof d, "mul n %d", n);
  } else {
    for (int i = 0; i < 256; i++) t[i] = R(-128, 127);
    upload(); if (npu_lut(a, o, n, t)) refused(__LINE__);
    for (int i = 0; i < n; i++) ref[i] = int8_t(t[uint8_t(a[i])]);
    snprintf(d, sizeof d, "lut n %d", n);
  }
  memcpy(o, ref.data(), n); return d;
}

static std::string block_like(int fill) {
  areset();
  const bool big = !R(0, 3);                             // several parts per local buffer; steps over 64 bytes: each row is a transfer of its own
  int len = big ? R(40, 400) : R(1, 40), n = big ? R(9, 120) : R(1, 200); char d[120];
  int ds = len + (big && R(0, 1) ? R(65, 200) : R(0, 20)), ss = len + (big && R(0, 1) ? R(65, 200) : R(0, 9));
  if (!R(0, 3)) ds = len;
  uint32_t t0 = npu_busy_cycles;
  if (fill) {
    int8_t *o = alloc(n * ds); int v = R(-128, 127);
    upload(); if (npu_fill(o, int8_t(v), len, n, ds)) refused(__LINE__);
    for (int i = 0; i < n; i++) memset(o + i * ds, v, len);
  } else {
    int8_t *a = alloc(n * ss), *o = alloc(n * ds);
    upload(); if (npu_copy(a, o, len, n, ss, ds)) refused(__LINE__);
    for (int i = 0; i < n; i++) memcpy(o + i * ds, a + i * ss, len);
  }
  auto &pf = perf[fill ? "fill" : "copy"]; pf.first += len * n; pf.second += npu_busy_cycles - t0;
  snprintf(d, sizeof d, "%s len %d n %d dst step %d", fill ? "fill" : "copy", len, n, ds);
  return d;
}

#ifdef NPU_COP
// Random graphs with npu_fuse(1): branches, results used much later or never, memory that is used again, in-place operators, tensors read with another
// shape, host code in between. A tensor has to be right in DRAM after npu_sync() unless npu_dead() was called.
static bool talk;
static std::string chain() {
  struct Ten { int at, h, w, c; bool live; int size() const { return h * w * c; } };
  static std::vector<uint8_t> want(MEM), used(MEM);
  std::vector<Ten> t;
  std::string story;
  int bad = 0, line = 0;
  std::vector<std::function<void()>> calls;               // everything again, for the next frame
  int tweak = -1;                                         // this convolution with another parameter
  alignas(64) static uint64_t lists[1 << 16];             // npu_replay
  if (R(0, 1)) npu_replay(R(0, 4) ? lists : nullptr, R(0, 2) ? 1 << 16 : R(0, 6000));
  const int floor_ = 140 * 1024;                          // tensors below, constants above
  areset();
  for (int i = 0; i < MEM; i++) want[i] = shadow[i];
  std::fill(used.begin(), used.end(), 0);
  upload();
  heap = floor_;
  const auto say = [&](const char *f, auto... a) { char b[240]; snprintf(b, sizeof b, f, a...); story += b; if (talk) printf("%s", b), fflush(stdout); };
  const auto place = [&](int n) {                         // somewhere no live tensor is
    for (int k = 0; k < 40; k++) {
      int at = R(0, 3) ? 0 : R(0, floor_ - n - 1);
      if (R(0, 2) && !t.empty()) { const Ten &u = t[R(0, int(t.size()) - 1)]; at = u.at + (R(0, 1) ? u.size() : 0) + (R(0, 2) ? 0 : R(0, 70)); }
      bool ok = at >= 0 && at + n <= floor_;
      for (const Ten &u : t) ok &= !u.live || at >= u.at + u.size() || at + n <= u.at;
      if (ok) return at;
    }
    return -1;
  };
  int again = -1;                                         // memory to use for the next tensor if it is free
  const auto add = [&](int h, int w, int c) {
    const int n = h * w * c;
    bool ok = again >= 0 && again + n <= floor_;
    for (const Ten &u : t) ok &= !u.live || again >= u.at + u.size() || again + n <= u.at;
    const int at = n > 60000 ? -1 : ok ? again : place(n);
    again = -1;
    if (at >= 0) t.push_back({at, h, w, c, true}), memset(&used[at], 1, h * w * c); return at >= 0; };
  const auto host = [&](const Ten &z) { for (int i = 0; i < z.size(); i++) dram[z.at + i] = want[z.at + i]; };      // computed by the host
  const auto snap = [&](const Ten &z) { calls.push_back([z, mine = std::vector<uint8_t>(&want[z.at], &want[z.at] + z.size())] { if (npu_sync()) refused(__LINE__); memcpy(dram + z.at, mine.data(), mine.size()); }); };
  const auto look = [&] {
    host_writes(); memcpy(sent, shadow, MEM);
    for (size_t k = 0; k < t.size(); k++) if (t[k].live) for (int i = 0; i < t[k].size(); i++) if (dram[t[k].at + i] != want[t[k].at + i]) {
      if (bad++ < 3) say("  after operator %d: tensor %zu [%d,%d,%d]: is %d, should be %d\n", line, k, i / (t[k].w * t[k].c), i / t[k].c % t[k].w, i % t[k].c, int8_t(dram[t[k].at + i]), int8_t(want[t[k].at + i]));
    }
    for (int i = 0; i < MEM; i++) if (!used[i] && dram[i] != shadow[i] && bad++ < 3) say("  after operator %d: stray write at %x\n", line, i);
  };
  const bool blocks = R(0, 1);                            // like MobileNet: more channels, depthwise, fewer channels, sum or a smaller copy of the input
  int stage = 0, base = 0, wide = -1;
  const bool forget = !R(0, 2);                           // the input of a block is not needed after its first operator
  bool blocks_off = false;
  const bool tight = blocks && R(0, 3);                   // room for the input, the constants and the output of a depthwise operator with stride 2, but not for all of its input
  const int size = R(0, 2), most = size ? size * 24 : 12, deep = tight ? 10 : blocks ? 24 : size ? 48 : 20;
  const int views = R(0, 3) ? 9 : 2;                      // how often a tensor is read with another shape
  const bool flat = !blocks && !R(0, 2);                  // fewer rows than engines
  const bool image = !R(0, 2);                            // few channels: the first convolution is folded
  if (!(tight ? add(CFG_CORES * R(8, 16), R(3, 14), R(2, deep)) : add(flat ? R(2, 5) : R(2, most), R(1, most), image ? R(1, 5) : R(1, deep)))) return "";
  if (R(0, 1)) add(t[0].h, t[0].w, t[0].c);
  const int more = R(3, 6);
  if (tight) cop_local = uint32_t((t[0].h + CFG_CORES - 1) / CFG_CORES * t[0].w * t[0].c * (20 + 5 * more + R(2, 16) * more) / 20 + t[0].c * more * (t[0].c + 50) + 512) & ~255u;
  for (Ten &u : t) say("  tensor %dx%dx%d at %x\n", u.h, u.w, u.c, u.at);
  for (Ten &u : t) for (int i = 0; i < u.size(); i++) want[u.at + i] = shadow[u.at + i];
  const std::vector<Ten> given = t;                      // inputs of the graph
  const std::vector<uint8_t> before(shadow, shadow + MEM);
  npu_fuse(1);
  const int ops = R(2, 24);
  // rare by chance: 1: slopes whose period does not divide a row; 2: a large result that the next operator reads with another shape and the one after it as it is;
  // 3: a sum of two tensors that turn out to have different rows; 4: a large result that can wait until another one has been read with another shape
  static const int scripts[] = {0, 0, 1, 2, 4};
  const int script = blocks || flat ? 0 : t.size() == 2 && R(0, 1) ? 3 : scripts[R(0, 4)], steps = script == 4 ? 4 : 3;
  int step = 0, made = -1;
  int open = 0;                                           // batches: they change nothing, also if they are nested or npu_sync() comes in the middle
  const auto batch = [&](int on) {
    say("      npu_batch(%d)\n", on);
    open += on ? 1 : -1, calls.push_back([=] { if (npu_batch(on)) refused(__LINE__); }), calls.back()();
  };
  for (line = 0; line < ops && !bad; line++) {
    if (R(0, 5) == 0) batch(!open || R(0, 1));
    int from = int(t.size()) - 1, other = -1;
    if (!t[from].live || R(0, 3) == 0) { std::vector<int> l; for (size_t i = 0; i < t.size(); i++) if (t[i].live) l.push_back(int(i)); if (l.empty()) break; from = l[R(0, int(l.size()) - 1)]; }
    Ten x = t[from];
    if (R(0, views) == 0) {                                // the same bytes with other dimensions, or some of the rows
      const int how = R(0, 3), n = x.size();
      if (how == 0) std::swap(x.h, x.w);
      else if (how == 1) { do x.c = R(1, 64); while (n % x.c); do x.h = R(1, 64); while (n / x.c % x.h); x.w = n / x.c / x.h; }
      else if (x.h > 2) x.h = R(2, x.h), x.at += R(0, t[from].h - x.h) * x.w * x.c;
      if (x.w > 4095 || x.h > 4095) continue;
    }
    int kind = R(0, 19), rc = 0, lo, hi;
    if (flat && !R(0, 4)) kind = 17;
    const int now_ = blocks && R(0, 7) ? stage : -1;      // 0: more channels, 1: pooling for the other branch (or not), 2: depthwise, 3: fewer channels, 4: sum
    if (now_ >= 0) {
      if (now_ == 0) base = int(t.size()) - 1, wide = -1;
      if (now_ == 1 && R(0, 1)) { stage = 2; line--; continue; }
      from = now_ < 2 ? base : now_ == 2 ? wide : int(t.size()) - 1;
      if (now_ == 1) for (int i = 0; i < int(t.size()); i++) if (t[i].live && i != base && i != wide && (forget || R(0, 1))) from = i;
      if (now_ == 1 && !t[from].live) { stage = 2; line--; continue; }
      if (from < 0 || !t[from].live) { stage = 0, base = int(t.size()) - 1; if (!t[base].live) blocks_off = true; if (blocks_off) break; line--; continue; }
      x = t[from];
      if (now_ == 1 && forget) again = t[base].at;          // over the input of the operator before, which may be postponed
      kind = now_ == 0 || now_ == 3 ? 0 : now_ == 1 ? 10 : now_ == 2 ? 6 : 11;
      stage = (now_ + 1) % 5;
    }
    const int part = script && step < steps ? step : -1;
    if (part >= 0 && script == 4) {                       // large, pooling, enlargement of a part of the pooled rows, depthwise from the large one
      from = part < 2 ? 0 : part == 2 ? int(t.size()) - 1 : made, x = t[from], kind = part == 0 ? 0 : part == 1 ? 10 : part == 2 ? 17 : 6;
      if (part == 2) { if (x.h > 2) x.h--, x.at += R(0, 1) * x.w * x.c; else std::swap(x.h, x.w); }
    } else if (part >= 0 && script == 3) {
      from = part == 2, x = t[from], kind = part ? 0 : 11, made = 1 - from;
      if (part == 2) std::swap(x.h, x.w);
    } else if (part >= 0) {
      if (part) from = made;
      if (!t[from].live) { step = 3; continue; }
      x = t[from], kind = part == 0 ? 0 : part == 2 ? 6 : script == 1 ? 13 : 0;
      if (part == 1 && script == 1) {
        const int n = x.size(), row = x.w * x.c;
        int c = 2;
        while (c <= 64 && (n % c || row % c == 0)) c++;
        if (c > 64 || n / c > 4095) { step = 3; continue; }
        x.h = 1, x.w = n / c, x.c = c;
      }
      if (part == 1 && script == 2) { if (x.h > 2) x.h--, x.at += R(0, 1) * x.w * x.c; else std::swap(x.h, x.w); }
      if (part == 2 && script == 1) x.at = t.back().at, from = int(t.size()) - 1;
    }
    int8_t *const in = (int8_t *)shadow + x.at;
    const int8_t *const rin = (const int8_t *)&want[x.at];
    const RuntimeShape is = shape(1, x.h, x.w, x.c);
    ract(lo, hi);
    if (kind < 11) {                                      // convolution, depthwise, max pooling
      npu_conv_t c = {};
      const int k = kind < 6 ? 0 : kind < 10 ? 1 : 2;
      const bool same = R(0, 2) != 0;
      c.in_h = x.h, c.in_w = x.w, c.in_c = x.c, c.out_c = k ? x.c : same && R(0, 1) ? x.c : R(0, 7) ? R(1, deep) : x.h * x.w < 60 ? R(100, 600) : R(100, 200);
      c.k_h = k || R(0, 1) ? R(1, 5) : 1, c.k_w = k || R(0, 1) ? R(1, 5) : 1, c.s_h = R(0, 3) ? 1 : R(1, 3), c.s_w = R(0, 3) ? 1 : R(1, 3);
      if (same) c.k_h |= 1, c.k_w |= 1;
      if (k < 2 && R(0, 5) == 0) c.dil_h = R(1, 3), c.dil_w = R(1, 3);
      if (now_ >= 0) {
        c.dil_h = c.dil_w = 0, c.k_h = c.k_w = now_ == 2 ? 3 + 2 * R(0, 1) : now_ == 1 ? 1 + 2 * R(0, 1) : 1, c.s_h = c.s_w = now_ == 2 ? tight && R(0, 3) ? 2 : R(1, 2) : now_ == 1 ? 2 : 1;
        if (now_ == 0) c.out_c = std::min(x.c * more, 144); else if (now_ == 3) c.out_c = t[base].c;
      }
      if (part == 0 && script != 3) c.out_c = x.c * R(2, 4);
      const int dh = std::max(c.dil_h, 1), dw = std::max(c.dil_w, 1), eh = (c.k_h - 1) * dh + 1, ew = (c.k_w - 1) * dw + 1;
      c.pad_t = now_ >= 0 ? eh / 2 : same ? eh / 2 : R(0, eh - 1), c.pad_l = now_ >= 0 || same ? ew / 2 : R(0, ew - 1);
      const int ph = x.h + c.pad_t + (now_ >= 0 || same ? eh / 2 : R(0, eh - 1)), pw = x.w + c.pad_l + (now_ >= 0 || same ? ew / 2 : R(0, ew - 1));
      if (ph < eh || pw < ew) continue;
      c.out_h = (ph - eh) / c.s_h + 1, c.out_w = (pw - ew) / c.s_w + 1;
      const int nw = k == 2 ? 0 : (k ? 1 : c.out_c) * c.k_h * c.k_w * x.c;
      if (heap + nw + 12 * c.out_c + 80 > MEM || !add(c.out_h, c.out_w, c.out_c)) continue;
      const Ten z = t.back();
      if (now_ == 0) wide = int(t.size()) - 1;
      int8_t *const w = alloc(nw);
      int32_t *const bias = alloc<int32_t>(c.out_c, 4), *const mult = alloc<int32_t>(c.out_c, 4), *const shift = alloc<int32_t>(c.out_c, 4);
      const bool uni = k < 2 && R(0, 5) == 0;
      int lg = 0; while ((1 << lg) < c.k_h * c.k_w * (k ? 1 : x.c)) lg++;
      c.in_off = R(-127, 128), c.out_off = R(-128, 127), c.act_min = lo, c.act_max = hi, c.u_mult = rmult(), c.u_shift = -R(5, 8 + lg);
      if (k < 2) {
        for (int i = 0; i < nw; i++) if (w[i] == -128) w[i] = -127;
        for (int i = 0; i < c.out_c; i++) bias[i] = R(-(1 << 17), 1 << 17), mult[i] = uni ? c.u_mult : rmult(), shift[i] = uni ? c.u_shift : -R(5, 8 + lg);
        c.weights = w, c.bias = R(0, 4) ? bias : nullptr, c.mult = uni ? nullptr : mult, c.shift = uni ? nullptr : shift;
      }
      host_writes(); memcpy(sent, shadow, MEM);
      c.in = in, c.out = (int8_t *)shadow + z.at;
      say("  %2d: %s %d%s -> %zu: %dx%dx%d at %x -> %dx%dx%d at %x k %dx%d s %dx%d pad %d,%d dil %d,%d %s\n", line, k == 0 ? "conv" : k == 1 ? "dw" : "pool", from, x.h == t[from].h ? "" : "*", t.size() - 1, x.h, x.w, x.c, x.at,
          z.h, z.w, z.c, z.at, c.k_h, c.k_w, c.s_h, c.s_w, c.pad_t, c.pad_l, dh, dw, uni ? "uni" : "");
      snprintf(now, sizeof now, "operator %d", line);
      rc = k == 0 ? npu_conv(&c) : k == 1 ? npu_dwconv(&c) : npu_maxpool(&c);
      const bool by_host = memcmp(shadow + z.at, sent + z.at, z.size());         // filters larger than the weight buffer: the host adds up
      if (by_host) memcpy(dram + z.at, shadow + z.at, z.size()), memcpy(sent + z.at, shadow + z.at, z.size());
      if (!rc) calls.push_back([=, &tweak, id = int(calls.size())] {
        npu_conv_t d = c;
        if (tweak == id) { if (id & 1) d.out_off ^= 1; else if (id & 2) d.act_max = d.act_min + 1; else d.pad_l = !d.pad_l; }
        if (k == 0 ? npu_conv(&d) : k == 1 ? npu_dwconv(&d) : npu_maxpool(&d)) refused(__LINE__);
        if (by_host) memcpy(dram + z.at, shadow + z.at, z.size());
      });
      if (rc && !refused(k ? 0 : c.k_w, x.c, k == 1 && (c.k_w > 8 || c.k_h * std::min(dw, c.out_w) > 32 || (dw > 1 && c.s_w > 1)) ? c.k_h * c.k_w : 0)) return "";
      const RuntimeShape os = shape(1, z.h, z.w, z.c), ws = shape(k ? 1 : c.out_c, c.k_h, c.k_w, x.c), bs(1, &c.out_c);
      int8_t *const o = (int8_t *)&want[z.at];
      if (k == 2) {
        PoolParams p = {}; p.filter_height = c.k_h, p.filter_width = c.k_w, p.stride_height = c.s_h, p.stride_width = c.s_w, p.padding_values.height = c.pad_t, p.padding_values.width = c.pad_l;
        p.quantized_activation_min = lo, p.quantized_activation_max = hi;
        reference_integer_ops::MaxPool(p, is, rin, os, o);
      } else {
        std::vector<int32_t> um(c.out_c, c.u_mult), us(c.out_c, c.u_shift);
        const int32_t *const m = uni ? um.data() : mult, *const sh = uni ? us.data() : shift;
        if (k == 0) {
          ConvParams p = {}; p.input_offset = c.in_off, p.output_offset = c.out_off, p.stride_height = c.s_h, p.stride_width = c.s_w, p.dilation_height_factor = dh, p.dilation_width_factor = dw;
          p.padding_values.height = c.pad_t, p.padding_values.width = c.pad_l, p.quantized_activation_min = lo, p.quantized_activation_max = hi;
          reference_integer_ops::ConvPerChannel(p, m, sh, is, rin, ws, w, bs, c.bias, os, o);
        } else {
          DepthwiseParams p = {}; p.input_offset = c.in_off, p.output_offset = c.out_off, p.stride_height = c.s_h, p.stride_width = c.s_w, p.dilation_height_factor = dh, p.dilation_width_factor = dw;
          p.depth_multiplier = 1, p.padding_values.height = c.pad_t, p.padding_values.width = c.pad_l, p.quantized_activation_min = lo, p.quantized_activation_max = hi;
          reference_integer_ops::DepthwiseConvPerChannel(p, m, sh, is, rin, ws, w, bs, c.bias, os, o);
        }
      }
    } else if (kind < 16) {                               // element by element
      const int what = (part == 1 && script == 1) || (x.c != t[from].c && R(0, 1)) ? 4 : kind < 13 ? 0 : R(0, 4);
      int n = x.size();         // sum, product, table, new scale, slopes
      if (what < 2) {
        std::vector<int> l;
        const bool loose = !R(0, 3);                      // other dimensions, as many bytes
        for (size_t i = 0; i < t.size(); i++) if (t[i].live && ((t[i].h == x.h && t[i].w == x.w && t[i].c == x.c) || (loose && t[i].size() == n)) && int(i) != from) l.push_back(int(i));
        other = l.empty() || R(0, 9) == 0 ? from : l[R(0, int(l.size()) - 1)];
        if (l.empty() && R(0, 2)) continue;
        if (x.at != t[from].at || x.h != t[from].h) other = from, x = t[from], n = x.size();
      }
      const int8_t *const a = (const int8_t *)&want[x.at], *const b = other < 0 ? nullptr : (const int8_t *)&want[t[other].at];
      if (heap + 5400 > MEM) continue;
      if (R(0, 5) == 0 && x.at == t[from].at && x.h == t[from].h) t.push_back(t[from]), t[from].live = false;
      else if (!add(x.h, x.w, x.c)) continue;
      const Ten z = t.back();
      const RuntimeShape e = shape(1, 1, 1, n);
      std::vector<int8_t> ref(n);
      npu_add_t m = {};
      m.a = (int8_t *)shadow + x.at, m.b = other < 0 ? nullptr : (int8_t *)shadow + t[other].at, m.out = (int8_t *)shadow + z.at, m.len = n;
      m.a_off = R(-127, 128), m.b_off = R(-127, 128), m.out_off = R(-128, 127), m.act_min = lo, m.act_max = hi, m.out_mult = rmult();
      static const char *const name[] = {"add", "mul", "lut", "requant", "prelu"};
      say("  %2d: %s %d %d -> %zu: %dx%dx%d at %x -> %x\n", line, name[what], from, other, t.size() - 1, x.h, x.w, x.c, x.at, z.at);
      if (what < 2) {
        ArithmeticParams p = {};
        m.left_shift = 20, m.a_mult = rmult(), m.b_mult = rmult(), m.a_shift = -R(0, 6), m.b_shift = -R(0, 6), m.out_shift = what ? R(-12, 1) : -R(16, 21);
        p.left_shift = 20, p.input1_offset = m.a_off, p.input2_offset = m.b_off, p.output_offset = m.out_off, p.input1_multiplier = m.a_mult, p.input2_multiplier = m.b_mult, p.output_multiplier = m.out_mult;
        p.input1_shift = m.a_shift, p.input2_shift = m.b_shift, p.output_shift = m.out_shift, p.quantized_activation_min = lo, p.quantized_activation_max = hi;
        rc = what ? npu_mul(&m) : npu_add(&m);
        if (what) reference_integer_ops::Mul(p, e, a, e, b, e, ref.data()); else reference_integer_ops::Add(p, e, a, e, b, e, ref.data());
      } else if (what == 2) {
        int32_t *const table = alloc<int32_t>(256, 4);
        for (int i = 0; i < 256; i++) table[i] = R(-128, 127);
        for (int i = 0; i < n; i++) ref[i] = int8_t(table[uint8_t(a[i])]);
        calls.push_back([=, mine = std::vector<int32_t>(table, table + 256)] { std::vector<int32_t> now(mine); if (npu_lut(m.a, m.out, n, now.data())) refused(__LINE__); });
        rc = npu_lut(m.a, m.out, n, table);
        for (int i = 0; i < 256; i++) table[i] = R(-128, 127);        // the caller uses it for something else now
      } else if (what == 3) {
        const int sh = R(-6, 3);
        rc = npu_requant(m.a, m.out, n, -m.a_off, m.out_off, m.out_mult, sh);
        calls.push_back([=] { if (npu_requant(m.a, m.out, n, -m.a_off, m.out_off, m.out_mult, sh)) refused(__LINE__); });
        reference_ops::Requantize(a, n, m.out_mult, sh, m.a_off, m.out_off, ref.data());
      } else {
        const int slopes = x.c * R(1, 4096 / x.c);
        int8_t *const sl = alloc(slopes);
        for (int i = x.c; i < slopes; i++) sl[i] = sl[i - x.c];
        m.b = sl, m.act_min = -128, m.act_max = 127, m.a_mult = rmult(), m.a_shift = R(-6, 1), m.out_shift = R(-12, 1);
        PreluParams p = {}; p.input_offset = m.a_off, p.alpha_offset = m.b_off, p.output_offset = m.out_off;
        p.output_multiplier_1 = m.a_mult, p.output_shift_1 = m.a_shift, p.output_multiplier_2 = m.out_mult, p.output_shift_2 = m.out_shift;
        reference_ops::BroadcastPrelu4DSlow(p, shape(1, 1, n / x.c, x.c), a, shape(1, 1, 1, x.c), sl, shape(1, 1, n / x.c, x.c), ref.data());
        calls.push_back([=, period = x.c, mine = std::vector<int8_t>(sl, sl + slopes)] { memcpy(sl, mine.data(), slopes); if (npu_prelu(&m, period, slopes)) refused(__LINE__); });
        rc = npu_prelu(&m, x.c, slopes);
        for (int i = 0; i < slopes; i++) sl[i] = int8_t(rng());
      }
      if (rc) refused(__LINE__);
      memcpy(&want[z.at], ref.data(), n);
      if (what < 2) calls.push_back([=] { if (what ? npu_mul(&m) : npu_add(&m)) refused(__LINE__); });
    } else if (kind == 16) {                              // more channels
      const int oc = x.c + R(1, 40), v = R(-128, 127);
      if (!add(x.h, x.w, oc)) continue;
      const Ten z = t.back();
      say("  %2d: widen %d -> %zu: %dx%dx%d at %x -> %d at %x\n", line, from, t.size() - 1, x.h, x.w, x.c, x.at, oc, z.at);
      int8_t *const o = (int8_t *)shadow + z.at;
      calls.push_back([=] { if (npu_widen(in, o, x.h * x.w, x.c, oc, v) && (npu_fill(o + x.c, int8_t(v), oc - x.c, x.h * x.w, oc) || npu_copy(in, o, x.c, x.h * x.w, x.c, oc))) refused(__LINE__); });
      calls.back()();
      for (int i = 0; i < x.h * x.w; i++) memcpy(&want[z.at + i * oc], rin + i * x.c, x.c), memset(&want[z.at + i * oc + x.c], v, oc - x.c);
    } else if (kind == 17) {                              // bilinear enlargement
      const int half = R(0, 1), sy = 1 << R(0, half ? 2 : 3), sx = 1 << R(0, half ? 2 : 3);
      if (!add(x.h * sy, x.w * sx, x.c)) continue;
      const Ten z = t.back();
      say("  %2d: enlarge %d -> %zu: %dx%dx%d at %x, %d x %d half %d at %x\n", line, from, t.size() - 1, x.h, x.w, x.c, x.at, sy, sx, half, z.at);
      rc = npu_enlarge(in, (int8_t *)shadow + z.at, x.h, x.w, x.c, sy, sx, half);
      ResizeBilinearParams p = {}; p.half_pixel_centers = half;
      const int32_t to[2] = {z.h, z.w};
      reference_ops::ResizeBilinearInteger(p, is, rin, shape(1, 1, 1, 2), to, shape(1, z.h, z.w, z.c), (int8_t *)&want[z.at]);
      if (rc) { if (npu_sync()) refused(__LINE__); host(z); snap(z); }
      else calls.push_back([=] { if (npu_enlarge(in, (int8_t *)shadow + z.at, x.h, x.w, x.c, sy, sx, half)) refused(__LINE__); });
    } else if (kind == 18) {                              // an operator that is not queued
      if (!add(x.h, x.w, x.c)) continue;
      const Ten z = t.back();
      say("  %2d: copy %d -> %zu at %x -> %x\n", line, from, t.size() - 1, x.at, z.at);
      calls.push_back([=] { if (npu_copy(in, (int8_t *)shadow + z.at, x.w * x.c, x.h, x.w * x.c, x.w * x.c)) refused(__LINE__); });
      calls.back()();
      memcpy(&want[z.at], rin, z.size());
    } else {                                              // the host reads everything and writes a tensor
      say("  %2d: host\n", line);
      if (npu_sync()) refused(__LINE__);
      look();
      if (bad || !add(R(2, most), R(1, most), R(1, deep))) continue;
      for (int i = 0; i < t.back().size(); i++) want[t.back().at + i] = uint8_t(rng());
      host(t.back()), snap(t.back());
    }
    if (rc && kind < 11) { if (npu_sync()) refused(__LINE__); host(t.back()), snap(t.back()); }
    if (part == 0 && script != 3) made = int(t.size()) - 1;
    step += part >= 0;
    for (int i = 0; i + 1 < int(t.size()); i++) if (t[i].live && !(part >= 0 && part < steps - 1 && (i == made || script > 2)) && (now_ >= 0 ? !(i == base && now_ < 4 && (now_ || !forget)) && !(i == wide && now_ < 2) && R(0, 19) : R(0, 9) < (i == from || i == other ? 6 : 1))) {
      say("      %d is not needed any more\n", i);
      npu_dead(shadow + t[i].at, uint32_t(t[i].size())), t[i].live = false;
      calls.push_back([=, at = t[i].at, n = t[i].size()] { npu_dead(shadow + at, uint32_t(n)); });
    }
  }
  if (talk) printf("    DRAM %llx\n", (unsigned long long)(uintptr_t)dram);
  cop_check.show = talk;
  if (R(0, 1)) while (open) batch(0);
  if (npu_fuse(0)) refused(__LINE__);
  cop_check.show = false;
  if (!bad) look();
  while (open) batch(0);
  const auto frame = [&] {                                // the same calls, everything but the inputs and constants destroyed
    for (int i = 0; i < MEM; i++) if (used[i]) dram[i] = uint8_t(rng());
    for (const Ten &u : given) memcpy(dram + u.at, &before[u.at], u.size());
    npu_fuse(1);
    for (const auto &f : calls) f();
    if (npu_fuse(0)) refused(__LINE__);
  };
  if (!bad && R(0, 2)) {
    line = 100, frame(), look();
    if (bad) say("  in the next frame\n");
    std::vector<int> l;                                   // and with another parameter somewhere: the lists that are kept must not be used
    for (int i = 0; i < int(calls.size()); i++) l.push_back(i);
    if (!bad && !l.empty()) {
      tweak = l[R(0, int(l.size()) - 1)];
      frame();
      const std::vector<uint8_t> got(dram, dram + MEM);
      npu_replay(nullptr, 0), frame();
      for (const Ten &u : t) if (u.live && memcmp(&got[u.at], dram + u.at, u.size()) && !bad++) say("  with another parameter in call %d: old command lists were used\n", tweak);
      memcpy(dram, want.data(), MEM);
    }
  }
  if (bad) printf("%s", talk ? "" : story.c_str()), memcpy(dram, shadow, MEM), dram[0] ^= 1;
  else memcpy(dram, shadow, MEM);
  return "graph";
}
#endif

int main(int argc, char **argv) {
  int seed = argc > 1 ? atoi(argv[1]) : 1, tests = argc > 2 ? atoi(argv[2]) : 300, fails = 0, done = 0;
  rng.seed(unsigned(seed));
  reset(seed);
  std::map<std::string, int> count;
#ifdef NPU_COP
  const bool graphs = argc > 3 && argv[3][0] == 'g';       // tb_npu <seed> <tests> graphs [talk]
  talk = argc > 4;
#endif
  while (done < tests) {
    int k = R(0, 17);
#ifdef NPU_COP
    std::string d = graphs ? chain() : R(0, 6) == 0 ? transposed() :
#else
    std::string d =
#endif
        k < 4 ? conv_like(0) : k < 6 ? conv_like(1) : k < 7 ? conv_like(2) : k < 9 ? add_like(0) : k < 10 ? add_like(1) : k < 12 ? block_like(k - 10) : k < 13 ? fc_like() : k < 16 ? raw_like(k - 13) : elem_like(k - 16);
    if (d.empty()) continue;
    done++; count[d.substr(0, d.find(' '))]++;
    int bad = check(d.c_str());
    if (bad) { printf("FAIL #%d %s: %d bytes\n", done, d.c_str(), bad); if (++fails >= 5) break; }
  }
  printf("seed %d: %d tests, %d failed |", seed, done, fails);
  for (auto &c : count) printf(" %s %d", c.first.c_str(), c.second);
  printf("\n");
#ifdef NPU_COP
  if (graphs) {
    const auto &f = npu_fuse_stats;
    printf("  %u operators in %u groups, %u on their own; in strips %u, postponed %u, rows computed twice %u, rows exchanged %u, first layers folded %u, replayed %u\n", f.fused, f.runs, f.single, f.strips, f.postponed, f.wide, f.halo, f.folded, f.replayed);
    return fails != 0;
  }
#endif
  if (argc > 3) for (auto &p : perf) printf("  %-8s %.2f units/cycle\n", p.first.c_str(), double(p.second.first) / double(p.second.second));
  return fails != 0;
}
