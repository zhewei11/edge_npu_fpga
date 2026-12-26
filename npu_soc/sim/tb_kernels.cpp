// SPDX-License-Identifier: Apache-2.0
// Randomised bit-exact test of the TFLite Micro kernels in npu_kernels*.cc: kernel + driver (npu.c) + NPU RTL against
// the upstream reference kernel, for random shapes, scales, zero points and broadcasts. Every case also runs without the NPU, as the PC build does.
//   tb_kernels <seed> <tests per operator> [operator]
// The program's own data segment plays the on-chip memory: it is copied to the RTL memory before every NPU job, and
// what the NPU wrote is copied back. The whole tensor area is compared afterwards, so stray writes are caught.
// In most tests some tensors lie outside the data segment, that is, in external memory that only the DMA functions reach.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "flatbuffers/flexbuffers.h"
#ifdef NPU_COP                              // the stand-alone coprocessor: it reaches all of this program's memory by itself
#define COP_HOOKS
#include "cop_model.h"
#else
#include "Vtb_kernels_top.h"
#include "Vtb_kernels_top___024root.h"
#endif
#include "npu.h"
#include "npu_fuser.h"
#include "npu_kernels.h"
#include "tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "tensorflow/lite/micro/fake_micro_context.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/mock_micro_graph.h"
#include "verilated.h"

namespace tflite { namespace testing { TfLiteIntArray* IntArrayFromInts(const int* a) { return reinterpret_cast<TfLiteIntArray*>(const_cast<int*>(a)); } } }   // for mock_micro_graph.cc

static const int MEM = 1 << 20, CHIP = 360 * 1024, SCRATCH = 240 * 1024, WORK = 160 * 1024;
alignas(16) static uint8_t chip_mem[CHIP], scratch_mem[SCRATCH], work_mem[WORK];
static uint8_t* ext_mem;                   // outside the data segment, CHIP bytes
static int work_size;                      // of this test; 0: none
extern "C" { uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] NPU_DMA __attribute__((aligned(16))); }
extern char data_start __asm("segment$start$__DATA"), data_end __asm("segment$end$__DATA");

#ifndef NPU_COP
static Vtb_kernels_top* top;
static uint64_t* snapshot;                 // what the RTL memory holds
static uint8_t* bank_[8];
static std::vector<uint32_t>* written;
static uint64_t clocks;
static uint64_t jobs_done;
static bool npu_off;                       // as in the PC build: every address is refused
#endif
int npu_fallbacks;
static std::mt19937 rng;
static int R(int lo, int hi) { return int(unsigned(lo) + unsigned(rng() % (unsigned(hi) - unsigned(lo) + 1u))); }
static float Scale(double lo, double hi) { return float(std::exp(std::log(lo) + (std::log(hi) - std::log(lo)) * (rng() / 4294967296.0))); }

#ifdef NPU_COP
#define npu_off cop_off
#define clocks (cop->now)
#define jobs_done (cop->lists)
#else
static void tick() {
  top->clk = 0; top->eval();
  if (top->wr_o) written->push_back(top->wr_addr_o & ~7u), written->push_back((top->wr_addr_o + 7) & ~7u);   // unaligned: two words
  top->clk = 1; top->eval(); clocks++;
}
static void upload() {
  const uint64_t* m = reinterpret_cast<const uint64_t*>(&data_start);
  const int n = int(&data_end - &data_start) / 8;
  for (int i = 0; i < n; i++)
    if (m[i] != snapshot[i]) {
      snapshot[i] = m[i];
      for (int b = 0; b < 8; b++) bank_[b][i] = uint8_t(m[i] >> (8 * b));
    }
}
extern "C" void npu_wr(uint32_t reg, uint32_t v) { if (reg == 0) upload();  /* R_CTRL: start */ top->reg_we = 1; top->reg_addr = reg; top->reg_wdata = v; tick(); top->reg_we = 0; }
extern "C" uint32_t npu_rd(uint32_t reg) { top->reg_addr = reg; tick(); top->eval(); return top->reg_rdata; }
extern "C" int npu_addr(const void* p, uint32_t* a) {
  const char* c = static_cast<const char*>(p);
  if (npu_off || c < &data_start || c >= &data_end) return -1;
  *a = uint32_t(c - &data_start);
  return 0;
}
static bool dma_pending;
static int Dma(void* chip, const void* ext, uint32_t n, bool store) {
  uint32_t a;
  const uint8_t* e = static_cast<const uint8_t*>(ext);
  if (npu_off || e < ext_mem || e + n > ext_mem + CHIP + 64) return -1;
  if (npu_addr(chip, &a) || npu_addr(static_cast<char*>(chip) + n - 1, &a) || n % 4 || reinterpret_cast<uintptr_t>(chip) % 4 || reinterpret_cast<uintptr_t>(ext) % 4 || dma_pending) {
    printf("bad DMA: %u bytes, chip %p, ext %p\n", n, chip, ext); exit(2);
  }
  if (store) memcpy(const_cast<uint8_t*>(e), chip, n); else memcpy(chip, ext, n);
  return dma_pending = true, 0;
}
extern "C" int npu_dma_start(void* chip, const void* ext, uint32_t n) { return Dma(chip, ext, n, false); }
extern "C" int npu_dma_store(void* ext, const void* chip, uint32_t n) { return Dma(const_cast<void*>(chip), ext, n, true); }
extern "C" void npu_dma_wait(void) { dma_pending = false; }
#endif
struct Memory {                            // everything the kernels may write
  std::vector<uint8_t> chip, ext;
  void Save() { chip.assign(chip_mem, chip_mem + CHIP), ext.assign(ext_mem, ext_mem + CHIP + 64); }
  void Restore() const { memcpy(chip_mem, chip.data(), CHIP), memcpy(ext_mem, ext.data(), CHIP + 64); }
};
#ifndef NPU_COP
extern "C" void npu_wait(void) {
  int irq = 0, n = 0;
  do { tick(); irq += top->irq_o; if (++n > 50000000) { printf("TIMEOUT\n"); exit(2); } } while (top->busy_o);
  tick(); irq += top->irq_o;
  if (irq != 1) { printf("irq count %d\n", irq); exit(2); }
  jobs_done++;
  for (int i = 0; i < 3; i++) tick();      // the memory registers its write port
  for (uint32_t a : *written)
    for (int b = 0; b < 8; b++) {
      uint8_t* p = reinterpret_cast<uint8_t*>(&data_start) + a + b;
      const uint8_t v = bank_[b][a / 8];
      if (reinterpret_cast<uint8_t*>(&snapshot[a / 8])[b] != v) *p = v, reinterpret_cast<uint8_t*>(&snapshot[a / 8])[b] = v;
    }
  written->clear();
}
#endif

static std::vector<uint8_t> options;        // of a custom operator

// ---- running one kernel (tensorflow/lite/micro/kernels/kernel_runner.cc with a larger buffer)
tflite::MicroContext* NewContext(TfLiteTensor*, int, tflite::SingleArenaBufferAllocator*, tflite::micro::MicroGraph*);   // tb_context.cc
struct Runner {
  TfLiteContext context = {};
  TfLiteNode node = {};
  TfLiteStatus Run(const TFLMRegistration& r, std::vector<TfLiteTensor> t, int outputs, const void* params, const std::vector<int>* wiring) {
    npu_set_work(work_size ? work_mem : nullptr, uint32_t(work_size));
    memset(scratch_mem, 0x5a, sizeof scratch_mem);
    auto* alloc = tflite::SingleArenaBufferAllocator::Create(scratch_mem, sizeof scratch_mem);
    tflite::micro::MockMicroGraph graph(alloc);
    NewContext(t.data(), int(t.size()), alloc, &graph)->InitTfLiteContext(&context);
    static int in[32], out[8];
    const int inputs = int(t.size()) - outputs;
    in[0] = wiring ? int(wiring->size()) : inputs;
    for (int i = 0; i < in[0]; i++) in[i + 1] = wiring ? (*wiring)[size_t(i)] : i;
    out[0] = outputs;
    for (int i = 0; i < outputs; i++) out[i + 1] = inputs + i;
    node.inputs = reinterpret_cast<TfLiteIntArray*>(in), node.outputs = reinterpret_cast<TfLiteIntArray*>(out);
    node.builtin_data = const_cast<void*>(params), node.user_data = nullptr;
    if (r.init) node.user_data = r.init(&context, reinterpret_cast<const char*>(options.data()), options.size());
    if (r.prepare && r.prepare(&context, &node) != kTfLiteOk) return kTfLiteError;
    return r.invoke(&context, &node);
  }
};

struct Test {                              // tensors of one test: inputs first, then the outputs
  std::vector<TfLiteTensor> t;
  std::vector<int> wiring;                 // if not empty: node inputs as tensor numbers, -1 = absent
  int outputs = 1, heap = 0, ext_heap = 0;
  bool some_ext;
  static int dims_[32][8];
  struct Q { int n; float scale[1024]; int nz; int zero[1024]; TfLiteAffineQuantization a; };
  static Q* q_;
  Test() {
    heap = R(0, 15), ext_heap = R(0, 15), some_ext = R(0, 3) != 0;
    const int sizes[] = {0, 9000, 20000, 50000, 90000, WORK};
    work_size = some_ext ? sizes[R(0, 5)] & ~15 : 0;
    for (int i = 0; i < CHIP; i += 4) { const uint32_t v = rng(), w = rng(); memcpy(chip_mem + i, &v, 4), memcpy(ext_mem + i, &w, 4); }
  }
  static int Count(const std::vector<int>& d) { int n = 1; for (int x : d) n *= x; return n; }
  void* Raw(int bytes, int align, bool constant) {
    const bool ext = some_ext && R(0, 1) && (constant || work_size);   // without a work area only constants
    int& h = ext ? ext_heap : heap;
    h = (h + R(0, 9) + align - 1) / align * align;
    void* p = (ext ? ext_mem : chip_mem) + h;
    h += bytes;
    if (h > CHIP) { printf("test too big\n"); exit(2); }
    return p;
  }
  TfLiteTensor& Add(TfLiteType type, const std::vector<int>& d, float scale, int zero, bool constant = false) {
    const int i = int(t.size()), size = type == kTfLiteInt8 || type == kTfLiteUInt8 ? 1 : type == kTfLiteInt16 ? 2 : 4, bytes = Count(d) * size;
    TfLiteTensor x = {};
    dims_[i][0] = int(d.size());
    for (size_t k = 0; k < d.size(); k++) dims_[i][k + 1] = d[k];
    x.type = type, x.dims = reinterpret_cast<TfLiteIntArray*>(dims_[i]), x.bytes = size_t(bytes);
    x.data.data = Raw(bytes, size, constant);
    x.allocation_type = constant ? kTfLiteMmapRo : kTfLiteArenaRw;
    x.params.scale = scale, x.params.zero_point = zero;
    Quant(x, i, std::vector<float>(1, scale), zero, 0);
    t.push_back(x);
    return t.back();
  }
  static void Quant(TfLiteTensor& x, int i, const std::vector<float>& s, int zero, int dim) {
    Q& q = q_[i];
    q.n = q.nz = int(s.size());
    for (size_t k = 0; k < s.size(); k++) q.scale[k] = s[k], q.zero[k] = zero;
    q.a.scale = reinterpret_cast<TfLiteFloatArray*>(&q.n), q.a.zero_point = reinterpret_cast<TfLiteIntArray*>(&q.nz), q.a.quantized_dimension = dim;
    x.quantization = {kTfLiteAffineQuantization, &q.a};
  }
  void Ints(const std::vector<int>& v) { memcpy(Add(kTfLiteInt32, {int(v.size())}, 0, 0, true).data.data, v.data(), v.size() * 4); }
};
int Test::dims_[32][8];
Test::Q* Test::q_ = new Test::Q[32];

struct Stat { int run, fast, refused, bad; uint64_t jobs, cycles; };
static std::map<std::string, Stat>* stats;

#ifdef NPU_COP
static bool Known(const std::string& name) {
  for (int i = 0; i <= tflite::BuiltinOperator_MAX; i++)
    if (name == tflite::EnumNameBuiltinOperator(tflite::BuiltinOperator(i))) return npu::Fuser::Known(tflite::BuiltinOperator(i));
  return false;
}
// The kernel as in a model: its inputs are still being computed, that is, the operators before it are in the driver's queue or in an open batch. Kernels
// that the scheduler knows (npu_fuser.h) have to call npu_sync() before the host looks at them. In DRAM there is something else until then.
static bool Late(Runner& r, Test& c, const TFLMRegistration& mine, const void* params, const std::vector<int>* wiring) {
  alignas(64) static uint8_t source[2 * CHIP] NPU_DMA;
  static int32_t same[256] NPU_DMA;
  for (int i = 0; i < 256; i++) same[i] = int8_t(i);
  const bool open = R(0, 1);
  int at = 0;
  npu_fuse(1);
  if (open) npu_batch(1);
  bool ok = true;
  for (size_t i = 0; i + size_t(c.outputs) < c.t.size(); i++) {
    const TfLiteTensor& t = c.t[i];
    const int n = int(t.bytes);
    if (t.allocation_type != kTfLiteArenaRw || t.type != kTfLiteInt8 || at + n > int(sizeof source)) continue;
    int8_t *const p = t.data.int8, *const q = reinterpret_cast<int8_t*>(source + at);
    at += (n + 63) & ~63;
    for (int k = 0; k < n; k++) q[k] = p[k], p[k] = int8_t(rng());
    ok &= (R(0, 1) ? npu_lut(q, p, n, same) : npu_copy(q, p, n, 1, 0, 0)) == 0;
  }
  ok &= r.Run(mine, c.t, c.outputs, params, wiring) == kTfLiteOk;
  ok &= npu_fuse(0) == 0;
  return (!open || npu_batch(0) == 0) && ok;
}
#endif

static bool Compare(const std::string& name, Test& c, const TFLMRegistration& ref, const TFLMRegistration& mine, const void* params, const std::string& what) {
  Stat& s = (*stats)[name];
  static Memory start, before, want, got;
  before.Save(), start = before;
  Runner r;
  const std::vector<int>* wiring = c.wiring.empty() ? nullptr : &c.wiring;
  if (r.Run(ref, c.t, c.outputs, params, wiring) != kTfLiteOk) { s.refused++; return true; }
  want.Save(), before.Restore();
  npu_fallbacks = 0; const uint64_t c0 = clocks, j0 = jobs_done;
  const bool ok = r.Run(mine, c.t, c.outputs, params, wiring) == kTfLiteOk;
  s.run++, s.jobs += jobs_done - j0, s.cycles += clocks - c0, s.fast += npu_fallbacks == 0;
  if (npu_fallbacks && getenv("FALLBACKS")) {              // which operators the NPU leaves to the CPU
    printf("CPU: %s %s types", name.c_str(), what.c_str());
    for (auto& t : c.t) printf(" %s", TfLiteTypeGetName(t.type));
    printf("\n");
  }
  int bad = 0;
  if (npu_work_mark()) bad++, printf("  %s: work area not released\n", name.c_str());
  got.Save(), before.Restore();
  npu_off = true;
  if (r.Run(mine, c.t, c.outputs, params, wiring) != kTfLiteOk) bad++, printf("  %s: error without the NPU\n", name.c_str());
  npu_off = false;
  before.Save();
  if (before.chip != want.chip || before.ext != want.ext) bad++, printf("  %s: wrong without the NPU\n", name.c_str());
#ifdef NPU_COP
  if (Known(name)) {
    start.Restore();
    if (!Late(r, c, mine, params, wiring)) bad++, printf("  %s: error when its inputs are late\n", name.c_str());
    before.Save();
    if (before.chip != want.chip || before.ext != want.ext) bad++, printf("  %s: wrong when its inputs are late\n", name.c_str());
  }
#endif
  for (int e = 0; e < 2; e++) {
    const std::vector<uint8_t>&g = e ? got.ext : got.chip, &w = e ? want.ext : want.chip;
    const uint8_t *base = e ? ext_mem : chip_mem, *o = c.t.back().data.uint8;
    for (size_t i = 0; ok && i < g.size(); i++)
      if (g[i] != w[i] && bad++ < 3) printf("  %s: %s out[%ld] = %d, expected %d\n", name.c_str(), e ? "ext" : "chip", long(base + i - o), int8_t(g[i]), int8_t(w[i]));
  }
  if (bad || !ok) {
    std::string where;
    for (auto& t : c.t) where += t.data.uint8 >= ext_mem && t.data.uint8 < ext_mem + CHIP ? 'X' : 'c';
    s.bad++; printf("%s FAILED (%d bytes%s) %s tensors %s work %d\n", name.c_str(), bad, ok ? "" : ", error returned", what.c_str(), where.c_str(), work_size);
    return false;
  }
  return true;
}
static std::string Str(const std::vector<int>& v) { std::string s = "["; for (int x : v) s += std::to_string(x) + " "; s.back() = ']'; return s; }
static int Zero() { const int k = R(0, 9); return k == 0 ? -128 : k == 1 ? 127 : k == 2 ? 0 : R(-128, 127); }
static int Batch(int in, int out) { return R(0, 5) ? 1 : std::max(std::min(R(2, 4), 100000 / std::max(in, out)), 1); }           // images, of so many bytes
static TfLiteFusedActivation Act() { const int k = R(0, 5); return k == 0 ? kTfLiteActRelu : k == 1 ? kTfLiteActRelu6 : k == 2 ? kTfLiteActReluN1To1 : kTfLiteActNone; }
static std::vector<int> Shape(int rank, int limit) {
  std::vector<int> d(size_t(rank), 1);
  for (int& x : d) x = R(0, 5) ? R(1, 24) : R(1, 200);
  while (Test::Count(d) > limit) { int& x = d[size_t(R(0, rank - 1))]; x = (x + 1) / 2; }
  return d;
}

static bool Broadcast(const std::string& name, const TFLMRegistration& ref, const TFLMRegistration& mine, const void* params, TfLiteFusedActivation act, bool only_rows = false) {
  Test c;
  std::vector<int> d = Shape(R(1, 4), 60000), o = d;
  const int kind = only_rows ? (R(0, 5) ? 2 : R(0, 4)) : R(0, 5);
  if (kind == 2 && !R(0, 3)) d = {R(50, 90), R(513, 800)}, o = d;                   // in several parts that begin and end within a row
  const int cut = kind == 2 && d.size() == 2 && d[1] > 512 ? 1 : R(0, int(d.size()));
  std::vector<int> e = d;
  if (kind == 5) for (int i = 0; i < int(d.size()); i++) (i < cut ? o : e)[size_t(i)] = 1;    // both: block and rows
  if (kind == 1) for (int i = 0; i < cut; i++) o[size_t(i)] = 1;                    // trailing block
  if (kind == 2) for (int i = cut; i < int(d.size()); i++) o[size_t(i)] = 1;        // one value per row
  if (kind == 3) o.assign(1, 1);                                                    // scalar
  if (kind == 4) for (int& x : o) x = R(0, 1) ? x : 1;                              // anything
  if (kind == 1 && R(0, 1)) o.erase(o.begin(), o.begin() + (cut == int(d.size()) ? cut - 1 : cut));
  const bool swap = R(0, 1) && !only_rows;
  const float sa = Scale(1e-3, 1), sb = R(0, 4) ? sa * Scale(0.05, 20) : sa;
  c.Add(kTfLiteInt8, swap ? o : e, sa, Zero()), c.Add(kTfLiteInt8, swap ? e : o, sb, Zero());
  const float so = name == "MUL" || name == "SQUARED_DIFFERENCE" ? sa * sb * Scale(2, 300) : std::max(sa, sb) * Scale(0.3, 3);
  c.Add(kTfLiteInt8, d, so, Zero());
  return Compare(name, c, ref, mine, params, Str(d) + (swap ? " swapped " : " ") + Str(o) + " act " + std::to_string(act));
}
static bool AddTest() { TfLiteAddParams p = {}; p.activation = Act(); return Broadcast("ADD", tflite::micro::Register_ADD(), npu::Add(), &p, p.activation); }
static bool SubTest() { TfLiteSubParams p = {}; p.activation = Act(); return Broadcast("SUB", tflite::micro::Register_SUB(), npu::Sub(), &p, p.activation); }
static bool MulTest() { TfLiteMulParams p = {}; p.activation = Act(); return Broadcast("MUL", tflite::micro::Register_MUL(), npu::Mul(), &p, p.activation); }
static bool SquaredDifferenceTest() { return Broadcast("SQUARED_DIFFERENCE", tflite::micro::Register_SQUARED_DIFFERENCE(), npu::SquaredDifference(), nullptr, kTfLiteActNone, true); }

static bool MeanTest() {
  Test c;
  const int rank = R(2, 4);
  std::vector<int> d = Shape(rank, 60000), axis, o;
  if (rank == 4 && R(0, 3)) d[0] = 1;
  const int from = R(0, rank - 1), to = R(from, rank - 1);
  std::vector<bool> red(size_t(rank), false);
  for (int i = from; i <= to; i++) axis.push_back(R(0, 1) ? i : i - rank), red[size_t(i)] = true;
  TfLiteReducerParams p = {};
  p.keep_dims = R(0, 1);
  for (int i = 0; i < rank; i++) if (!red[size_t(i)]) o.push_back(d[size_t(i)]); else if (p.keep_dims) o.push_back(1);
  if (o.empty()) o.push_back(1);
  const float s = Scale(1e-3, 1);
  const bool same = R(0, 4) == 0;
  const int z = Zero();
  c.Add(kTfLiteInt8, d, s, z), c.Ints(axis), c.Add(kTfLiteInt8, o, same ? s : s * Scale(0.05, 3), same ? z : Zero());
  if (R(0, 20) == 0) memset(c.t[0].data.data, R(0, 1) ? 0x80 : 0x7f, c.t[0].bytes);
  return Compare("MEAN", c, tflite::micro::Register_MEAN(), npu::Mean(), &p, Str(d) + " axis " + Str(axis));
}

static bool MatMulTest() {
  Test c;
  const int rank = R(2, 4), n = R(0, 5) ? R(1, 40) : R(1, 130), k = R(0, 5) ? R(1, 70) : R(1, 400), m = R(0, 5) ? R(1, 40) : R(1, 200);
  TfLiteBatchMatMulParams p = {};
  p.adj_x = R(0, 3) == 0, p.adj_y = R(0, 1);
  std::vector<int> a, b, o;
  for (int i = 0; i < rank - 2; i++) a.push_back(R(1, 3));
  b = o = a;
  if (rank > 2 && R(0, 9) == 0) b[0] = 1;                                           // broadcast batch
  a.push_back(p.adj_x ? k : n), a.push_back(p.adj_x ? n : k), b.push_back(p.adj_y ? m : k), b.push_back(p.adj_y ? k : m), o.push_back(n), o.push_back(m);
  if (Test::Count(a) > 60000 || Test::Count(b) > 60000 || Test::Count(o) > 60000) return true;
  const float sa = Scale(1e-3, 1), sb = Scale(1e-3, 1);
  c.Add(kTfLiteInt8, a, sa, Zero()), c.Add(kTfLiteInt8, b, sb, Zero()), c.Add(kTfLiteInt8, o, float(sa * sb * std::sqrt(k) * Scale(20, 300)), Zero());
  if (R(0, 20) == 0) memset(c.t[0].data.data, R(0, 1) ? 0x80 : 0x7f, c.t[0].bytes), memset(c.t[1].data.data, R(0, 1) ? 0x80 : 0x7f, c.t[1].bytes);
  return Compare("BATCH_MATMUL", c, tflite::micro::Register_BATCH_MATMUL(), npu::BatchMatMul(), &p, Str(a) + "x" + Str(b) + (p.adj_x ? " adj_x" : "") + (p.adj_y ? " adj_y" : "") + " zp " + std::to_string(c.t[0].params.zero_point) + " " + std::to_string(c.t[1].params.zero_point));
}

static bool TransposeTest() {
  Test c;
  const int rank = R(2, 5);
  std::vector<int> d = Shape(rank, 60000), perm, o;
  for (int i = 0; i < rank; i++) perm.push_back(i);
  for (int i = rank - 1; i > 0; i--) std::swap(perm[size_t(i)], perm[size_t(R(0, i))]);
  for (int x : perm) o.push_back(d[size_t(x)]);
  c.Add(kTfLiteInt8, d, 1, 0), c.Ints(perm), c.Add(kTfLiteInt8, o, 1, 0);
  TfLiteTransposeParams p = {};
  return Compare("TRANSPOSE", c, tflite::micro::Register_TRANSPOSE(), npu::Transpose(), &p, Str(d) + " perm " + Str(perm));
}

static bool ConcatTest() {
  Test c;
  const int rank = R(1, 4), n = R(2, 4), axis = R(0, rank - 1);
  std::vector<int> d = Shape(rank, 6000), o = d;
  TfLiteConcatenationParams p = {};
  p.axis = R(0, 1) ? axis : axis - rank;
  o[size_t(axis)] = 0;
  for (int i = 0; i < n; i++) {
    d[size_t(axis)] = R(1, 12) * (R(0, 3) ? 1 : 3), o[size_t(axis)] += d[size_t(axis)];
    if (Test::Count(o) > 100000) return true;
    c.Add(kTfLiteInt8, d, 0.5f, 3);
  }
  c.Add(kTfLiteInt8, o, 0.5f, 3);
  return Compare("CONCATENATION", c, tflite::micro::Register_CONCATENATION(), npu::Concatenation(), &p, Str(o) + " axis " + std::to_string(p.axis));
}

static bool Resize(bool bilinear) {
  Test c;
  const bool pixel = R(0, 12) == 0;
  const int h = pixel ? 1 : R(1, 12), w = pixel ? 1 : R(1, 14), ch = R(0, 5) ? R(1, 24) : R(1, 130);
  int sy = 1 << R(0, 3), sx = 1 << R(0, 3);
  if (bilinear && R(0, 1)) sy = sx = 2;
  std::vector<int> o = {1, h * sy, w * sx, ch};
  if (R(0, bilinear ? 3 : 9) == 0) o[1] = R(1, 40), o[2] = R(1, 40);
  if (Test::Count(o) > 100000) return true;
  TfLiteResizeNearestNeighborParams pn = {};
  TfLiteResizeBilinearParams pb = {};
  const int mode = R(0, 9);
  pn.align_corners = pb.align_corners = mode == 0, pn.half_pixel_centers = pb.half_pixel_centers = bilinear ? mode > 1 : mode > 5;
  o[0] = Batch(h * w * ch, Test::Count(o));
  c.Add(kTfLiteInt8, {o[0], h, w, ch}, 0.5f, 3), c.Ints({o[1], o[2]}), c.Add(kTfLiteInt8, o, 0.5f, 3);
  const std::string what = Str({h, w, ch}) + " to " + Str(o) + " mode " + std::to_string(mode);
  return bilinear ? Compare("RESIZE_BILINEAR", c, tflite::micro::Register_RESIZE_BILINEAR(), npu::ResizeBilinear(), &pb, what)
                  : Compare("RESIZE_NEAREST", c, tflite::micro::Register_RESIZE_NEAREST_NEIGHBOR(), npu::ResizeNearestNeighbor(), &pn, what);
}
static bool NearestTest() { return Resize(false); }
static bool BilinearTest() { return Resize(true); }

static bool SoftmaxTest() {
  Test c;
  const std::vector<int> d = Shape(R(1, 4), 20000);
  TfLiteSoftmaxParams p = {};
  p.beta = R(0, 3) ? 1.0f : Scale(0.1, 4);
  const float s = Scale(1e-3, 2);
  c.Add(kTfLiteInt8, d, s, Zero()), c.Add(kTfLiteInt8, d, 1.0f / 256, -128);
  return Compare("SOFTMAX", c, tflite::micro::Register_SOFTMAX(), npu::Softmax(), &p, Str(d) + " scale " + std::to_string(s));
}

static bool TransposeConvTest() {
  Test c;
  if (work_size) work_size = WORK;           // the kernel relies on room for a few rows, which ArenaPlanner provides
  int sh = R(1, 4), sw = R(0, 2) ? sh : R(1, 4), fh = R(0, 1) ? R(1, 5) : sh, fw = R(0, 1) ? R(1, 5) : sw;
  const int wide = R(0, 9) == 0;                                          // more than the weight buffer holds
  int ih = R(1, 10), iw = R(1, 10), ic = wide ? R(200, 1200) : R(0, 5) ? R(1, 24) : R(1, 140), oc = wide ? R(1, 12) : R(0, 5) ? R(1, 24) : R(1, 140);
  if (R(0, 2) == 0) {                                                     // a time series, as in speech decoders
    ih = fh = sh = 1, iw = R(1, 120), sw = R(1, 20), fw = R(0, 1) ? 2 * sw : R(1, 40), ic = R(1, 140), oc = R(0, 2) ? R(1, 3) : R(1, 60);
    if (R(0, 1)) std::swap(ih, iw), std::swap(fh, fw), std::swap(sh, sw);
  }
  TfLiteTransposeConvParams p = {};
  p.stride_height = sh, p.stride_width = sw, p.padding = R(0, 1) ? kTfLitePaddingSame : kTfLitePaddingValid, p.activation = Act();
  int oh, ow;
  if (p.padding == kTfLitePaddingSame) oh = ih * sh - R(0, sh - 1), ow = iw * sw - R(0, sw - 1);
  else oh = (ih - 1) * sh + fh + (R(0, 4) ? 0 : R(0, sh - 1)), ow = (iw - 1) * sw + fw + (R(0, 4) ? 0 : R(0, sw - 1));
  if (oh * ow * oc > 40000 || oc * fh * fw * ic > 120000) return true;
  const float si = Scale(1e-3, 1);
  const int batch = Batch(ih * iw * ic, oh * ow * oc * 2);
  c.Ints({batch, oh, ow, oc});
  TfLiteTensor& f = c.Add(kTfLiteInt8, {oc, fh, fw, ic}, 1, 0, true);
  for (size_t i = 0; i < f.bytes; i++) if (f.data.int8[i] == -128) f.data.int8[i] = -127;
  std::vector<float> s;
  const float base = Scale(1e-3, 0.1);
  for (int i = 0; i < oc; i++) s.push_back(base * Scale(0.3, 3));
  Test::Quant(f, 1, s, 0, 0), f.params.scale = s[0];
  c.Add(kTfLiteInt8, {batch, ih, iw, ic}, si, Zero());
  if (R(0, 3)) { TfLiteTensor& b = c.Add(kTfLiteInt32, {oc}, si * s[0], 0, true); for (int i = 0; i < oc; i++) b.data.i32[i] = R(-60000, 60000); }
  c.Add(kTfLiteInt8, {batch, oh, ow, oc}, float(si * base * std::sqrt(double(fh * fw * ic) / (sh * sw)) * Scale(40, 200)), Zero());
  return Compare("TRANSPOSE_CONV", c, tflite::micro::Register_TRANSPOSE_CONV(), npu::TransposeConv(), &p,
                 Str({batch, ih, iw, ic}) + " to " + Str({oh, ow, oc}) + " kernel " + Str({fh, fw}) + " stride " + Str({sh, sw}) + (p.padding == kTfLitePaddingSame ? " same" : " valid"));
}

static int Same(int in, int s) { return (in + s - 1) / s; }
static void PerChannel(Test& c, int index, int n, int dim, float base, bool symmetric = true) {
  TfLiteTensor& f = c.t[size_t(index)];
  for (size_t i = 0; symmetric && i < f.bytes; i++) if (f.data.int8[i] == -128) f.data.int8[i] = -127;
  std::vector<float> s;
  for (int i = 0; i < n; i++) s.push_back(base * Scale(0.3, 3));
  Test::Quant(f, index, s, 0, dim), f.params.scale = s[0];
}
static void Bias(Test& c, int n, float scale) {
  if (!R(0, 3)) return;
  TfLiteTensor& b = c.Add(kTfLiteInt32, {n}, scale, 0, true);
  for (int i = 0; i < n; i++) b.data.i32[i] = R(-60000, 60000);
}

static bool ConvTest() {
  Test c;
  int fh = R(1, 5), fw = R(1, 5), ic = R(1, 40), oc = R(1, 40), groups = 1, dh = 1, dw = 1, sh = R(1, 3), sw = R(1, 3), ih = R(1, 12), iw = R(1, 12);
  const int kind = R(0, 5);
  if (kind == 0) fh = R(2, 5), fw = R(1, 4), ic = 4096 / (fh * fw) + R(1, 200), oc = R(1, 20);   // larger than the weight buffer
  if (kind == 1) groups = R(2, 4), ic = groups * R(1, 20), oc = groups * R(1, 20);
  if (kind == 1 && R(0, 1)) groups = ic = oc = R(2, 60);          // depthwise, written as a grouped convolution
  if (kind == 2) sh = sw = 1, dh = R(1, 5), dw = R(1, 5), fh = R(1, 3), fw = R(1, 3), ih = R(1, 24), iw = R(1, 24);
  if (kind == 3) ih = R(8, 60), iw = R(8, 60), ic = R(1, 24), oc = R(1, 24);                     // many rows
  if (kind == 4 && R(0, 1)) fh = fw = sh = sw = 1, ih = 1, iw = R(1, 200);
  if (kind == 4 && R(0, 9) == 0) ih = R(2, 3), iw = R(4000, 9000), ic = R(1, 3), oc = R(1, 3);   // more columns than an engine counts
  if (kind == 5) {                                                // a time series
    ih = fh = sh = 1, iw = R(1, 400), fw = R(1, 9), dw = R(0, 1) ? 1 << R(0, 6) : R(1, 20), ic = R(1, 80), oc = R(1, 80);
    if (R(0, 1)) std::swap(ih, iw), std::swap(fh, fw), std::swap(sh, sw), std::swap(dh, dw);
  }
  TfLiteConvParams p = {};
  p.stride_height = sh, p.stride_width = sw, p.dilation_height_factor = dh, p.dilation_width_factor = dw, p.activation = Act();
  const int eh = (fh - 1) * dh + 1, ew = (fw - 1) * dw + 1;
  p.padding = ih < eh || iw < ew || R(0, 1) ? kTfLitePaddingSame : kTfLitePaddingValid;
  const bool same = p.padding == kTfLitePaddingSame;
  const int oh = same ? Same(ih, sh) : (ih - eh + sh) / sh, ow = same ? Same(iw, sw) : (iw - ew + sw) / sw;
  if (ih * iw * ic > 100000 || oh * ow * oc > 100000) return true;
  const float si = Scale(1e-3, 1), base = Scale(1e-3, 0.1);
  const int batch = Batch(ih * iw * ic, oh * ow * oc);
  c.Add(kTfLiteInt8, {batch, ih, iw, ic}, si, Zero());
  c.Add(kTfLiteInt8, {oc, fh, fw, ic / groups}, 1, 0, true);
  PerChannel(c, 1, oc, 0, base);
  Bias(c, oc, si * base);
  c.Add(kTfLiteInt8, {batch, oh, ow, oc}, float(si * base * std::sqrt(double(fh * fw * ic / groups)) * Scale(40, 200)), Zero());
  return Compare("CONV_2D", c, tflite::micro::Register_CONV_2D(), npu::Conv2D(), &p,
                 Str({batch, ih, iw, ic}) + " to " + Str({oh, ow, oc}) + " kernel " + Str({fh, fw}) + " stride " + Str({sh, sw}) + " dilation " + Str({dh, dw}) + " groups " + std::to_string(groups) + (same ? " same" : " valid"));
}

static bool DepthwiseTest() {
  Test c;
  const bool dilated = R(0, 2) == 0;
  int fh = R(1, 7), fw = R(1, 7), sh = dilated ? 1 : R(1, 3), sw = dilated ? 1 : R(1, 3), dh = dilated ? R(1, 4) : 1, dw = dilated ? R(1, 4) : 1;
  int ih = R(1, 40), iw = R(1, 40);
  if (R(0, 2) == 0) {                                             // a time series, also with long kernels
    ih = fh = sh = dh = 1, iw = R(1, 500), fw = R(0, 1) ? R(1, 8) : R(9, 40), sw = R(0, 2) ? 1 : R(1, 3), dw = R(0, 1) ? 1 << R(0, 6) : R(1, 20);
    if (R(0, 1)) std::swap(ih, iw), std::swap(fh, fw), std::swap(sh, sw), std::swap(dh, dw);
  }
  int ic = R(0, 9) == 0 ? 1 : R(1, 60), mult = ic == 1 || R(0, 9) == 0 ? R(1, 8) : 1;
  if (R(0, 39) == 0) ih = R(2, 3), iw = R(4000, 9000), ic = R(1, 3), mult = 1;
  const int oc = ic * mult;
  TfLiteDepthwiseConvParams p = {};
  p.stride_height = sh, p.stride_width = sw, p.dilation_height_factor = dh, p.dilation_width_factor = dw, p.depth_multiplier = mult, p.activation = Act();
  const int eh = (fh - 1) * dh + 1, ew = (fw - 1) * dw + 1;
  p.padding = ih < eh || iw < ew || R(0, 1) ? kTfLitePaddingSame : kTfLitePaddingValid;
  const bool same = p.padding == kTfLitePaddingSame;
  const int oh = same ? Same(ih, sh) : (ih - eh + sh) / sh, ow = same ? Same(iw, sw) : (iw - ew + sw) / sw;
  if (oh * ow * oc > 100000) return true;
  const float si = Scale(1e-3, 1), base = Scale(1e-3, 0.1);
  const int batch = Batch(ih * iw * ic, oh * ow * oc);
  c.Add(kTfLiteInt8, {batch, ih, iw, ic}, si, Zero());
  c.Add(kTfLiteInt8, {1, fh, fw, oc}, 1, 0, true);
  PerChannel(c, 1, oc, 3, base);
  Bias(c, oc, si * base);
  c.Add(kTfLiteInt8, {batch, oh, ow, oc}, float(si * base * std::sqrt(double(fh * fw)) * Scale(40, 200)), Zero());
  return Compare("DEPTHWISE_CONV_2D", c, tflite::micro::Register_DEPTHWISE_CONV_2D(), npu::DepthwiseConv2D(), &p,
                 Str({batch, ih, iw, ic}) + " x" + std::to_string(mult) + " kernel " + Str({fh, fw}) + " stride " + Str({sh, sw}) + " dilation " + Str({dh, dw}) + (same ? " same" : " valid"));
}

static bool FullyConnectedTest() {
  Test c;
  int batches = R(0, 1) ? 1 : R(1, 60), ic = R(0, 3) ? R(1, 200) : R(1, 1500), oc = R(1, 200);
  if (R(0, 9) == 0) ic = R(2, 5) * R(1000, 4000), oc = R(1, 100000 / ic), batches = R(1, 2);      // after a large flatten
  if (ic * oc > 100000 || batches * ic > 60000) return true;
  TfLiteFullyConnectedParams p = {};
  p.activation = Act(), p.keep_num_dims = R(0, 1);
  const float si = Scale(1e-3, 1), base = Scale(1e-3, 0.1);
  c.Add(kTfLiteInt8, {batches, ic}, si, Zero());
  c.Add(kTfLiteInt8, {oc, ic}, base, 0, true);
  for (size_t i = 0; i < c.t[1].bytes; i++) if (c.t[1].data.int8[i] == -128) c.t[1].data.int8[i] = -127;
  Bias(c, oc, si * base);
  c.Add(kTfLiteInt8, {batches, oc}, float(si * base * std::sqrt(double(ic)) * Scale(40, 200)), Zero());
  return Compare("FULLY_CONNECTED", c, tflite::micro::Register_FULLY_CONNECTED(), npu::FullyConnected(), &p, Str({batches, ic, oc}));
}

static bool Pool(bool max) {
  Test c;
  int fh = R(1, 6), fw = R(1, 6), ih = R(1, 40), iw = R(1, 40);
  const int sh = R(1, 4), sw = R(1, 4), wide = R(0, 29) == 0, ch = wide ? R(1, 3) : R(0, 5) || ih * iw > 200 ? R(1, 60) : R(200, 700);
  if (wide) ih = R(2, 4), iw = R(4000, 8000);
  if (R(0, 5) == 0) fh = ih, fw = iw;                                               // global
  TfLitePoolParams p = {};
  p.stride_height = sh, p.stride_width = sw, p.filter_height = fh, p.filter_width = fw, p.activation = Act();
  p.padding = ih < fh || iw < fw || R(0, 1) ? kTfLitePaddingSame : kTfLitePaddingValid;
  const bool same = p.padding == kTfLitePaddingSame;
  const int oh = same ? Same(ih, sh) : (ih - fh + sh) / sh, ow = same ? Same(iw, sw) : (iw - fw + sw) / sw;
  const float s = Scale(1e-2, 1);
  const int z = Zero();
  const int batch = Batch(ih * iw * ch, oh * ow * ch);
  c.Add(kTfLiteInt8, {batch, ih, iw, ch}, s, z), c.Add(kTfLiteInt8, {batch, oh, ow, ch}, s, z);
  const std::string what = Str({batch, ih, iw, ch}) + " kernel " + Str({fh, fw}) + " stride " + Str({sh, sw}) + (same ? " same" : " valid");
  return max ? Compare("MAX_POOL_2D", c, tflite::micro::Register_MAX_POOL_2D(), npu::MaxPool2D(), &p, what)
             : Compare("AVERAGE_POOL_2D", c, tflite::micro::Register_AVERAGE_POOL_2D(), npu::AveragePool2D(), &p, what);
}
static bool MaxPoolTest() { return Pool(true); }
static bool AvgPoolTest() { return Pool(false); }

static TfLiteType AnyType() { const int k = R(0, 9); return k == 0 ? kTfLiteFloat32 : k == 1 ? kTfLiteInt32 : k == 2 ? kTfLiteInt16 : kTfLiteInt8; }
static bool PadTest() {
  Test c;
  const int rank = R(1, 4);
  std::vector<int> d = Shape(rank, 20000), o = d, pads;
  if (rank == 4 && R(0, 9)) d[0] = o[0] = 1;
  for (int i = 0; i < rank; i++) {
    const bool on = (rank < 4 || i) && R(0, 1);
    pads.push_back(on ? R(0, 5) : 0), pads.push_back(on ? R(0, 5) : 0);
    o[size_t(i)] += pads[size_t(2 * i)] + pads[size_t(2 * i + 1)];
  }
  if (Test::Count(o) > 100000) return true;
  const int z = Zero();
  c.Add(kTfLiteInt8, d, 0.5f, z);
  c.Add(kTfLiteInt32, {rank, 2}, 0, 0, true), memcpy(c.t[1].data.data, pads.data(), pads.size() * 4);
  const bool v2 = R(0, 1);
  if (v2) c.Add(kTfLiteInt8, {1}, 0.5f, z, true);
  c.Add(kTfLiteInt8, o, 0.5f, z);
  TfLitePadParams p = {};
  return Compare("PAD", c, v2 ? tflite::micro::Register_PADV2() : tflite::micro::Register_PAD(), v2 ? npu::PadV2() : npu::Pad(), &p, Str(d) + " by " + Str(pads));
}

static bool SplitTest() {
  Test c;
  const int rank = R(1, 4), n = R(1, 4), axis = R(0, rank - 1), kind = R(0, 2);     // SPLIT, SPLIT_V, UNPACK
  const TfLiteType type = AnyType();
  std::vector<int> o = Shape(rank, 6000), d = o, sizes;
  c.outputs = n;
  if (kind == 2) {
    d.insert(d.begin() + axis, n);
    if (rank == 4) return true;
    c.Add(type, d, 0.5f, 3);
    for (int i = 0; i < n; i++) c.Add(type, o, 0.5f, 3);
    TfLiteUnpackParams p = {n, axis};
    return Compare("UNPACK", c, tflite::micro::Register_UNPACK(), npu::Unpack(), &p, Str(d) + " axis " + std::to_string(axis));
  }
  d[size_t(axis)] = 0;
  for (int i = 0; i < n; i++) sizes.push_back(kind ? R(1, 12) : o[size_t(axis)]), d[size_t(axis)] += sizes.back();
  if (Test::Count(d) > (type == kTfLiteInt8 ? 60000 : 30000)) return true;
  if (kind == 0) c.Ints({R(0, 1) ? axis : axis - rank}), c.Add(type, d, 0.5f, 3);
  else c.Add(type, d, 0.5f, 3), c.Ints(sizes), c.Ints({axis});
  for (int x : sizes) o[size_t(axis)] = x, c.Add(type, o, 0.5f, 3);
  TfLiteSplitParams p = {n};
  TfLiteSplitVParams pv = {n};
  return kind == 0 ? Compare("SPLIT", c, tflite::micro::Register_SPLIT(), npu::Split(), &p, Str(d) + " axis " + std::to_string(axis))
                   : Compare("SPLIT_V", c, tflite::micro::Register_SPLIT_V(), npu::SplitV(), &pv, Str(d) + " axis " + std::to_string(axis));
}

static bool PackTest() {
  Test c;
  const int rank = R(1, 3), n = R(1, 4), axis = R(0, rank);
  const TfLiteType type = AnyType();
  std::vector<int> d = Shape(rank, 6000), o = d;
  o.insert(o.begin() + axis, n);
  for (int i = 0; i < n; i++) c.Add(type, d, 0.5f, 3);
  c.Add(type, o, 0.5f, 3);
  TfLitePackParams p = {n, R(0, 1) ? axis : axis - rank - 1};
  return Compare("PACK", c, tflite::micro::Register_PACK(), npu::Pack(), &p, Str(o) + " axis " + std::to_string(axis));
}

static bool SliceTest() {
  Test c;
  const int rank = R(1, 4);
  const bool strided = R(0, 2) != 0;
  const TfLiteType type = AnyType();
  std::vector<int> d = Shape(rank, 20000), begin, end, stride, size;
  for (int x : d) {
    const int s = strided && R(0, 1) ? R(1, 3) : 1, a = R(0, 2) ? R(0, x - 1) : 0, b = R(0, 2) ? R(a + 1, x) : x;
    begin.push_back(a), end.push_back(b), stride.push_back(s), size.push_back((b - a + s - 1) / s);
  }
  c.Add(type, d, 0.5f, 3), c.Ints(begin);
  if (strided) c.Ints(end), c.Ints(stride); else c.Ints(size);
  c.Add(type, size, 0.5f, 3);
  TfLiteStridedSliceParams p = {};
  const std::string what = Str(d) + " from " + Str(begin) + " size " + Str(size) + " stride " + Str(stride);
  return strided ? Compare("STRIDED_SLICE", c, tflite::micro::Register_STRIDED_SLICE(), npu::StridedSlice(), &p, what)
                 : Compare("SLICE", c, tflite::micro::Register_SLICE(), npu::Slice(), nullptr, what);
}

static bool DepthSpaceTest() {
  Test c;
  const int b = R(1, 4), h = R(1, 14), w = R(1, 14), ch = R(1, 12), n = R(0, 9) ? 1 : 2;
  const std::vector<int> deep = {n, h, w, ch * b * b}, wide = {n, h * b, w * b, ch};
  if (Test::Count(deep) > 60000) return true;
  const bool to_space = R(0, 1);
  c.Add(kTfLiteInt8, to_space ? deep : wide, 0.5f, 3), c.Add(kTfLiteInt8, to_space ? wide : deep, 0.5f, 3);
  TfLiteDepthToSpaceParams pd = {b};
  TfLiteSpaceToDepthParams ps = {b};
  return to_space ? Compare("DEPTH_TO_SPACE", c, tflite::micro::Register_DEPTH_TO_SPACE(), npu::DepthToSpace(), &pd, Str(deep) + " block " + std::to_string(b))
                  : Compare("SPACE_TO_DEPTH", c, tflite::micro::Register_SPACE_TO_DEPTH(), npu::SpaceToDepth(), &ps, Str(wide) + " block " + std::to_string(b));
}

static bool BatchSpaceTest() {
  Test c;
  const int rank = R(0, 3) ? 4 : 3, n = R(0, 5) ? 1 : 2, bh = R(1, 4), bw = rank == 4 ? R(1, 4) : 1, ch = R(1, 20);
  const int h = R(1, 24), w = rank == 4 ? R(1, 24) : 1, top = R(0, bh), left = rank == 4 ? R(0, bw) : 0;
  int bottom = R(0, 3), right = rank == 4 ? R(0, 3) : 0;
  while ((h + top + bottom) % bh) bottom++;
  while ((w + left + right) % bw) right++;
  std::vector<int> image = {n, h, w, ch}, grid = {n * bh * bw, (h + top + bottom) / bh, (w + left + right) / bw, ch};
  if (rank == 3) image.erase(image.begin() + 2), grid.erase(grid.begin() + 2);
  if (Test::Count(grid) > 60000) return true;
  const bool to_batch = R(0, 1);
  const int z = Zero();
  c.Add(kTfLiteInt8, to_batch ? image : grid, 0.5f, z);
  rank == 4 ? c.Ints({bh, bw}) : c.Ints({bh});
  c.Add(kTfLiteInt32, {rank - 2, 2}, 0, 0, true);
  const int pads[4] = {top, bottom, left, right};
  memcpy(c.t[2].data.data, pads, size_t(rank - 2) * 8);
  c.Add(kTfLiteInt8, to_batch ? grid : image, 0.5f, z);
  const std::string what = Str(image) + " blocks " + Str(grid) + " pads " + Str({top, bottom, left, right});
  return to_batch ? Compare("SPACE_TO_BATCH_ND", c, tflite::micro::Register_SPACE_TO_BATCH_ND(), npu::SpaceToBatchNd(), nullptr, what)
                  : Compare("BATCH_TO_SPACE_ND", c, tflite::micro::Register_BATCH_TO_SPACE_ND(), npu::BatchToSpaceNd(), nullptr, what);
}

static bool PreluTest() {
  Test c;
  const std::vector<int> d = {1, R(1, 30), R(1, 30), R(1, 60)};
  std::vector<int> a = {1, 1, d[3]};
  const int kind = R(0, 5);
  if (kind == 0) a = {1, 1, 1};
  if (kind == 1) a = {d[1], d[2], d[3]};
  if (kind == 2) a = {d[1], 1, 1};                                                  // slopes per row: left to the reference
  const float s = Scale(1e-3, 1);
  c.Add(kTfLiteInt8, d, s, Zero()), c.Add(kTfLiteInt8, a, Scale(1e-3, 1e-2), R(0, 1) ? 0 : Zero(), true), c.Add(kTfLiteInt8, d, s * Scale(0.3, 3), Zero());
  return Compare("PRELU", c, tflite::micro::Register_PRELU(), npu::Prelu(), nullptr, Str(d) + " alpha " + Str(a));
}

static bool ExtremeTest() {
  Test c;
  const bool max = R(0, 1), swap = R(0, 1);
  const std::vector<int> d = Shape(R(1, 4), 20000), o = R(0, 1) ? d : std::vector<int>(1, 1);
  c.Add(kTfLiteInt8, swap ? o : d, 0.5f, 3), c.Add(kTfLiteInt8, swap ? d : o, 0.5f, 3), c.Add(kTfLiteInt8, d, 0.5f, 3);
  return Compare(max ? "MAXIMUM" : "MINIMUM", c, max ? tflite::micro::Register_MAXIMUM() : tflite::micro::Register_MINIMUM(), max ? npu::Maximum() : npu::Minimum(), nullptr, Str(d) + Str(o));
}

static bool ConvertTest() {
  Test c;
  const std::vector<int> d = Shape(R(1, 4), 20000);
  const int kind = R(0, 4), n = Test::Count(d);
  const float s = Scale(1e-3, 1);
  if (kind == 4) {
    const bool u = R(0, 1);
    c.Add(u ? kTfLiteUInt8 : kTfLiteInt8, d, s, u ? R(0, 255) : Zero()), c.Add(kTfLiteFloat32, d, 0, 0);
    return Compare("DEQUANTIZE", c, tflite::micro::Register_DEQUANTIZE(), npu::Dequantize(), nullptr, Str(d));
  }
  const TfLiteType from = kind == 0 ? kTfLiteUInt8 : kind == 1 ? kTfLiteFloat32 : kTfLiteInt8, to = kind == 2 ? kTfLiteUInt8 : kTfLiteInt8;
  c.Add(from, d, s, from == kTfLiteUInt8 ? R(0, 255) : Zero());
  if (kind == 1) for (int i = 0; i < n; i++) c.t[0].data.f[i] = float(R(-400, 400)) * s * (R(0, 1) ? 0.5f : 0.37f);
  c.Add(to, d, s * Scale(0.3, 3), to == kTfLiteUInt8 ? R(0, 255) : Zero());
  return Compare("QUANTIZE", c, tflite::micro::Register_QUANTIZE(), npu::Quantize(), nullptr, Str(d) + " kind " + std::to_string(kind));
}

// Upstream has FLOAT32 only, so the expected values come from double precision, which is exact for INT32.
template <bool kMod>
static TfLiteStatus FloorReference(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *a = context->GetEvalTensor(context, node->inputs->data[0]), *b = context->GetEvalTensor(context, node->inputs->data[1]);
  TfLiteEvalTensor* out = context->GetEvalTensor(context, node->outputs->data[0]);
  int n = 1, nb = 1;
  for (int i = 0; i < out->dims->size; i++) n *= out->dims->data[i];
  for (int i = 0; i < b->dims->size; i++) nb *= b->dims->data[i];
  for (int i = 0; i < n; i++) {
    const double x = a->data.i32[i], y = b->data.i32[nb == 1 ? 0 : i], q = std::floor(x / y);
    out->data.i32[i] = int32_t(kMod ? x - q * y : q);
  }
  return kTfLiteOk;
}
static bool FloorTest() {
  Test c;
  const bool mod = R(0, 1);
  const std::vector<int> d = Shape(R(1, 4), 500), o = R(0, 1) ? d : std::vector<int>(1, 1);
  const int hi = R(0, 1) ? 60 : 1 << 30;
  TfLiteTensor a = c.Add(kTfLiteInt32, d, 0, 0), b = c.Add(kTfLiteInt32, o, 0, 0);
  c.Add(kTfLiteInt32, d, 0, 0);
  for (int i = 0; i < Test::Count(d); i++) a.data.i32[i] = R(-hi, hi);
  for (int i = 0; i < Test::Count(o); i++) b.data.i32[i] = R(1, hi) * (R(0, 1) ? 1 : -1);
  TFLMRegistration ref = tflite::micro::Register_FLOOR_DIV();
  ref.invoke = mod ? FloorReference<true> : FloorReference<false>;
  return Compare(mod ? "FLOOR_MOD" : "FLOOR_DIV", c, ref, mod ? npu::FloorMod() : npu::FloorDiv(), nullptr, Str(d) + Str(o));
}

// Upstream only takes FLOAT32: give it what DEQUANTIZE makes of the INT8 tensors.
static float detect_scale[2];
static int detect_zero[2];
static TfLiteStatus DetectReference(TfLiteContext* context, TfLiteNode* node) {
  static float buffer[2][12000];
  TfLiteEvalTensor saved[2];
  for (int k = 0; k < 2; k++) {
    TfLiteEvalTensor* t = context->GetEvalTensor(context, node->inputs->data[k]);
    saved[k] = *t;
    if (t->type != kTfLiteInt8) continue;
    int n = 1;
    for (int i = 0; i < t->dims->size; i++) n *= t->dims->data[i];
    for (int i = 0; i < n; i++) buffer[k][i] = static_cast<float>(static_cast<double>(detect_scale[k]) * (t->data.int8[i] - detect_zero[k]));
    t->type = kTfLiteFloat32, t->data.f = buffer[k];
  }
  const TfLiteStatus s = tflite::Register_DETECTION_POSTPROCESS()->invoke(context, node);
  for (int k = 0; k < 2; k++) *context->GetEvalTensor(context, node->inputs->data[k]) = saved[k];
  return s;
}

static bool DetectTest() {
  Test c;
  const bool quantized = R(0, 1);
  const int n = R(0, 9) ? R(1, 60) : R(500, 900), classes = R(1, 10), background = R(0, 1), most = n > 60 ? 1 : R(1, 10), levels = R(0, 1) ? 256 : R(2, 20);
  const float h = float(R(1, 5)), xy = float(R(1, 10)), spread = Scale(0.2, 3);
  const float thresholds[] = {0.0f, 1e-8f, 0.3f, 0.6f, -INFINITY};
  flexbuffers::Builder f;
  f.Map([&] {
    f.Int("max_detections", most), f.Int("max_classes_per_detection", R(0, 9) || quantized ? 1 : 2), f.Int("num_classes", classes);
    if (R(0, 1)) f.Bool("use_regular_nms", R(0, 5) == 0 && !quantized);
    if (R(0, 1)) f.Int("detections_per_class", R(1, 5));
    f.Float("nms_score_threshold", thresholds[R(0, 4)]), f.Float("nms_iou_threshold", Scale(0.1, 1));
    f.Float("y_scale", xy), f.Float("x_scale", xy), f.Float("h_scale", h), f.Float("w_scale", h);
  });
  f.Finish(), options = f.GetBuffer();
  detect_scale[0] = spread / 100, detect_zero[0] = R(-20, 20), detect_scale[1] = 1.0f / 256, detect_zero[1] = -128;
  const TfLiteType type = quantized ? kTfLiteInt8 : kTfLiteFloat32;
  TfLiteTensor b = c.Add(type, {1, n, 4}, detect_scale[0], detect_zero[0]), s = c.Add(type, {1, n, classes + background}, detect_scale[1], detect_zero[1]), a = c.Add(kTfLiteFloat32, {n, 4}, 0, 0, true);
  for (int i = 0; i < 4 * n; i++) (quantized ? void(b.data.int8[i] = int8_t(R(-100, 100))) : void(b.data.f[i] = float(R(-100, 100)) * 0.01f * spread)), a.data.f[i] = i % 4 < 2 ? Scale(0.02, 1) : Scale(0.03, 0.9);
  if (quantized) for (int i = 0; i < n * (classes + background); i++) s.data.int8[i] = int8_t(R(0, levels - 1) - 128);
  else for (int i = 0; i < n * (classes + background); i++) s.data.f[i] = float(R(0, levels - 1)) / float(levels);
  c.outputs = 4;
  TFLMRegistration ref = *tflite::Register_DETECTION_POSTPROCESS();
  ref.invoke = DetectReference;
  const int k = 2 * most;                                          // room for max_classes_per_detection = 2
  c.Add(kTfLiteFloat32, {1, k, 4}, 0, 0), c.Add(kTfLiteFloat32, {1, k}, 0, 0), c.Add(kTfLiteFloat32, {1, k}, 0, 0), c.Add(kTfLiteFloat32, {1}, 0, 0);
  for (size_t i = 3; i < 7; i++) memset(c.t[i].data.data, 0, c.t[i].bytes);          // upstream leaves missing detections undefined
  const bool ok = Compare(quantized ? "DETECT_INT8" : "DETECT", c, ref, *npu::DetectionPostprocess(), nullptr, std::to_string(n) + " boxes, " + std::to_string(classes) + " classes");
  options.clear();
  return ok;
}

static bool TableTest() {
  Test c;
  const std::vector<int> d = Shape(R(1, 4), 30000);
  const int kind = R(0, 3);
  const float s = Scale(1e-2, 0.2);
  if (kind == 3) {                                               // FLOAT32 behind a DEQUANTIZE: few different values
    const TFLMRegistration ref[] = {tflite::micro::Register_SQRT(), tflite::micro::Register_EXP(), tflite::micro::Register_LOG(), tflite::micro::Register_RSQRT()};
    const TFLMRegistration mine[] = {npu::Sqrt(), npu::Exp(), npu::Log(), npu::Rsqrt()};
    const int f = R(0, 3), zero = f == 1 ? 100 : -1, levels = R(0, 1) ? 255 : 40000;
    TfLiteTensor in = c.Add(kTfLiteFloat32, d, 0, 0);
    for (int i = 0; i < Test::Count(d); i++) in.data.f[i] = float(R(0, levels) - zero) * s * 0.1f;
    c.Add(kTfLiteFloat32, d, 0, 0);
    return Compare("FLOAT", c, ref[f], mine[f], nullptr, Str(d) + " function " + std::to_string(f));
  }
  c.Add(kTfLiteInt8, d, s, Zero()), c.Add(kTfLiteInt8, d, kind == 0 ? 1.0f / 256 : kind == 1 ? 1.0f / 128 : s, kind == 0 ? -128 : kind == 1 ? 0 : Zero());
  return kind == 0 ? Compare("LOGISTIC", c, tflite::micro::Register_LOGISTIC(), npu::Logistic(), nullptr, Str(d))
       : kind == 1 ? Compare("TANH", c, tflite::micro::Register_TANH(), npu::Tanh(), nullptr, Str(d))
                   : Compare("HARD_SWISH", c, tflite::micro::Register_HARD_SWISH(), npu::HardSwish(), nullptr, Str(d));
}

static bool LstmTest() {
  Test c;
  const int b = R(0, 2) ? 1 : R(1, 3), t = R(1, 6), ni = R(1, 80), ns = R(1, 80);
  TfLiteUnidirectionalSequenceLSTMParams p = {};
  p.time_major = R(0, 1), p.activation = kTfLiteActTanh, p.cell_clip = R(0, 1) ? 0 : Scale(1, 8);
  const std::vector<int> seq = p.time_major ? std::vector<int>{t, b} : std::vector<int>{b, t};
  const float si = Scale(1e-3, 0.1), so = 1.0f / 128;
  const int zo = R(-20, 20);
  c.wiring.assign(24, -1);
  const auto add = [&](int slot, TfLiteType type, std::vector<int> d, float s, int z, bool constant) {
    c.wiring[size_t(slot)] = int(c.t.size());
    TfLiteTensor& x = c.Add(type, d, s, z, constant);
    if (constant && type == kTfLiteInt8) for (size_t i = 0; i < x.bytes; i++) if (x.data.int8[i] == -128) x.data.int8[i] = -127;
    if (constant && type == kTfLiteInt32) for (int i = 0; i < d[0]; i++) x.data.i32[i] = R(-20000, 20000);
    return s;
  };
  add(0, kTfLiteInt8, {seq[0], seq[1], ni}, si, Zero(), false);
  float w[4];
  for (int i = 0; i < 4; i++) w[i] = add(1 + i, kTfLiteInt8, {ns, ni}, Scale(1e-3, 2e-2), 0, true);
  for (int i = 0; i < 4; i++) add(5 + i, kTfLiteInt8, {ns, ns}, Scale(1e-3, 2e-2), 0, true);
  for (int i = 0; i < 4; i++) add(12 + i, kTfLiteInt32, {ns}, si * w[i], 0, true);
  const bool ext = c.some_ext;
  c.some_ext = false;                                                               // the interpreter keeps variables on the chip
  add(18, kTfLiteInt8, {b, ns}, so, zo, false), c.t.back().is_variable = true;
  add(19, kTfLiteInt16, {b, ns}, std::ldexp(1.0f, -R(9, 13)), 0, false), c.t.back().is_variable = true;
  c.some_ext = ext;
  c.Add(kTfLiteInt8, {seq[0], seq[1], ns}, so, zo);
  return Compare("LSTM", c, tflite::micro::Register_UNIDIRECTIONAL_SEQUENCE_LSTM(), npu::UnidirectionalSequenceLSTM(), &p, Str({b, t, ni, ns}) + (p.time_major ? " time major" : ""));
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int seed = argc > 1 ? atoi(argv[1]) : 1, n = argc > 2 ? atoi(argv[2]) : 100;
  const std::string only = argc > 3 ? argv[3] : "";
#ifndef NPU_COP
  if (&data_end - &data_start > MEM) { printf("data segment %ld bytes, larger than the RTL memory\n", long(&data_end - &data_start)); return 2; }
#endif
  ext_mem = static_cast<uint8_t*>(calloc(CHIP + 64, 1));
  stats = new std::map<std::string, Stat>;
#ifdef NPU_COP
  cop_open(seed % 2, unsigned(seed));
  cop_allow(chip_mem, CHIP), cop_allow(ext_mem, CHIP + 64), cop_allow(scratch_mem, SCRATCH), cop_allow(work_mem, WORK);
  if (!cop_ready()) { printf("the driver does not accept this NPU\n"); return 2; }
#else
  written = new std::vector<uint32_t>, snapshot = static_cast<uint64_t*>(calloc(MEM, 1));
  top = new Vtb_kernels_top;
  auto* r = top->rootp;
#define B(n) bank_[n] = &r->tb_kernels_top__DOT__i_mem__DOT__g_bank__BRA__##n##__KET____DOT__i_ram__DOT__mem[0];
  B(0) B(1) B(2) B(3) B(4) B(5) B(6) B(7)
#undef B
  for (uint8_t* b : bank_) memset(b, 0, MEM / 8);
  top->rst = 1; for (int i = 0; i < 4; i++) tick(); top->rst = 0; tick();
#endif
  const struct { const char* name; bool (*fn)(); } tests[] = {
      {"CONV_2D", ConvTest}, {"ADD", AddTest}, {"SUB", SubTest}, {"MUL", MulTest}, {"SQUARED_DIFFERENCE", SquaredDifferenceTest}, {"MEAN", MeanTest},
      {"BATCH_MATMUL", MatMulTest}, {"TRANSPOSE", TransposeTest}, {"CONCATENATION", ConcatTest}, {"RESIZE_NEAREST", NearestTest},
      {"RESIZE_BILINEAR", BilinearTest}, {"SOFTMAX", SoftmaxTest}, {"TRANSPOSE_CONV", TransposeConvTest},
      {"DEPTHWISE_CONV_2D", DepthwiseTest}, {"FULLY_CONNECTED", FullyConnectedTest}, {"MAX_POOL_2D", MaxPoolTest}, {"AVERAGE_POOL_2D", AvgPoolTest},
      {"PAD", PadTest}, {"SPLIT", SplitTest}, {"PACK", PackTest}, {"SLICE", SliceTest}, {"DEPTH_SPACE", DepthSpaceTest}, {"BATCH_SPACE", BatchSpaceTest},
      {"PRELU", PreluTest}, {"MAX_MIN", ExtremeTest}, {"CONVERT", ConvertTest}, {"TABLE", TableTest}, {"LSTM", LstmTest}, {"FLOOR_DIV", FloorTest}, {"DETECT", DetectTest}};
  int bad = 0;
  for (const auto& t : tests) {
    if (!only.empty() && only != t.name) continue;
    int fails = 0;
    for (int i = 0; i < n && fails < 3; i++) { rng.seed(unsigned(seed * 1000003 + i)); if (!t.fn()) fails++, printf("   seed %d test %d\n", seed, i); }
    bad += fails;
  }
  printf("%-20s %6s %6s %6s %6s %8s %12s\n", "operator", "tests", "fast", "failed", "invalid", "jobs", "NPU cycles");
  for (const auto& s : *stats) printf("%-20s %6d %6d %6d %6d %8llu %12llu\n", s.first.c_str(), s.second.run, s.second.fast, s.second.bad, s.second.refused, (unsigned long long)s.second.jobs, (unsigned long long)s.second.cycles);
#ifdef NPU_COP
  if (cop_refused) printf("%llu addresses out of the NPU's reach\n", (unsigned long long)cop_refused), bad++;
#endif
  printf(bad ? "FAILED\n" : "PASS seed %d\n", seed);
  return bad != 0;
}
