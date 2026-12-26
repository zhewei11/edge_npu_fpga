// SPDX-License-Identifier: Apache-2.0
// Directed tests of the coprocessor's host side: registers, interrupts, faults and recovery, lists of dependent operators.
// The operators themselves are covered by tb_npu.cpp and tb_kernels.cpp with -DNPU_COP.      tb_cop [seed [number of job streams, nothing else]]
#include <string>
#include <vector>
#define COP_HOOKS
#include "cop_model.h"
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
extern "C" { uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64]; }

static uint64_t W(int op, uint64_t v = 0) { return uint64_t(op) << 56 | v; }
static uint64_t P(const void* p) { return reinterpret_cast<uint64_t>(p); }
alignas(4096) static uint8_t mem[1 << 20], want[1 << 20];
static uint32_t R(int lo, int hi) { return uint32_t(lo + int(cop->rng() % unsigned(hi - lo + 1))); }
static void fill() { for (auto& b : mem) b = uint8_t(cop->rng()); memcpy(want, mem, sizeof mem); }
static std::vector<uint64_t> list;
static void move(int op, int region, uint64_t off, uint32_t local, uint32_t len, uint32_t rows, int32_t estep, int32_t lstep) {
  list.push_back(W(op, uint64_t(region) << 52 | (off & 0xffffffffffffull)));
  list.push_back(uint64_t(rows) << 48 | uint64_t(len) << 24 | local), list.push_back(uint64_t(uint32_t(lstep)) << 32 | uint32_t(estep));
}
static int run() { cop->start(list.data(), uint32_t(list.size())); list.clear(); return cop->finish(); }
static int copy_1k(int region, uint64_t from, uint64_t to) {
  move(COP_LOAD, region, from, 0, 1024, 1, 0, 0), list.push_back(W(COP_WAIT, 2)), move(COP_STORE, region, to, 0, 1024, 1, 0, 0), list.push_back(W(COP_END));
  return run();
}

static void registers() {
  CHECK(cop->rd(COP_ID) == 0x4e505543);
  CHECK(cop->rd(COP_CONFIG) == (uint32_t(CFG_N) << 24 | CFG_WAW << 16 | CFG_KB));
  CHECK(cop->rd(COP_CONFIG2) == (CFG_BANKS << 24 | CFG_XB << 16 | CFG_RQ << 8 | CFG_CORES));
  CHECK(cop->rd(COP_STATUS) == 0);
  cop->region(3, 0x1234567890ff8ull, 0xabcdef012345ull);
  CHECK(cop->rd(COP_REGION + 0x30) == 0x67890ff8 && cop->rd(COP_REGION + 0x34) == 0x12345 && cop->rd(COP_REGION + 0x38) == 0xef012345 && cop->rd(COP_REGION + 0x3c) == 0xabcd);
  cop->region(3, 0, 0);
  CHECK(cop->rd(COP_VERSION) >> 16 == 2 && cop->rd(COP_AXI) == 0x23);
  cop->wr(COP_IRQ_ENABLE, 2, 1), cop->wr(COP_IRQ_ENABLE, 2, 0), cop->wr(COP_DOORBELL, 9, 0), cop->wr(COP_DOORBELL, 9, 7);      // not whole words: no effect
  CHECK(cop->rd(COP_IRQ_ENABLE) == (COP_IRQ_DONE | COP_IRQ_ERROR) && cop->rd(COP_STATUS) == 0);
  for (uint32_t a : {0x18u, 0x1cu, 0x20u, 0x84u, 0xffcu}) {                 // write only, or nothing there
    if (a != COP_DOORBELL) cop->wr(a, 0x55aa55aa);
    CHECK(cop->rd(a) == 0);
  }
  CHECK(cop->rd(COP_STATUS) == 0 && cop->rd(COP_ID) == 0x4e505543);
}
static void signals() {
  cop->wr(COP_IRQ_ENABLE, 7);
  list = {W(COP_NOP), W(COP_SIGNAL, 41), W(COP_SIGNAL, 1ull << 32 | 42), W(COP_END), W(99), W(99)};   // nothing after END is executed
  cop->start(list.data(), 6);
  while (!cop->t.irq_o) cop->tick();
  CHECK(cop->rd(COP_IRQ_STATUS) & COP_IRQ_SIGNAL);
  CHECK(cop->rd(COP_FENCE) == 42);
  for (int i = 0; i < 3000; i++) cop->tick();
  CHECK(cop->rd(COP_IRQ_STATUS) == (COP_IRQ_SIGNAL | COP_IRQ_DONE) && cop->rd(COP_STATUS) == 0 && cop->rd(COP_COUNT) == 4);
  cop->wr(COP_IRQ_STATUS, COP_IRQ_SIGNAL);
  CHECK(cop->t.irq_o && cop->rd(COP_IRQ_STATUS) == COP_IRQ_DONE);
  cop->wr(COP_IRQ_ENABLE, 0);
  CHECK(!cop->t.irq_o);
  cop->wr(COP_IRQ_STATUS, 7), cop->wr(COP_IRQ_ENABLE, COP_IRQ_DONE | COP_IRQ_ERROR), list.clear();
}
static void transfers(int n) {                     // 2-D copies with any alignment and step, also longer than the queue
  for (int i = 0; i < n; i++) {
    fill();
    uint32_t local = R(0, 50);
    struct Job { uint32_t local, len, rows; int32_t estep, lstep; } j[6];
    uint32_t at = R(0, 100);
    const int jobs = int(R(1, 6));
    for (int k = 0; k < jobs; k++) {
      Job& b = j[k];
      b = {local, R(1, R(0, 3) ? 60 : CFG_KB < 512 ? CFG_KB * 1024 / 80 : 3000), R(1, 12), 0, 0};        // 6 x 12 rows fit
      b.lstep = int32_t(b.len + R(0, 9)), b.estep = int32_t(b.len + R(0, 200));
      const bool back = R(0, 3) == 0;              // negative step in DRAM
      const uint32_t span = (b.rows - 1) * uint32_t(b.estep) + b.len;
      if (back) b.estep = -b.estep;
      move(COP_LOAD, 0, P(mem) + at + (back ? span - b.len : 0), b.local, b.len, b.rows, b.estep, b.lstep);
      for (uint32_t r = 0; r < b.rows; r++) memcpy(want + 512 * 1024 + b.local + r * uint32_t(b.lstep), want + at + (back ? span - b.len : 0) + int64_t(r) * b.estep, b.len);
      at += span + R(0, 30), local += b.rows * uint32_t(b.lstep) + R(0, 9);
    }
    list.push_back(W(COP_WAIT, COP_LOADS));
    for (int k = 0; k < jobs; k++) move(COP_STORE, 0, P(mem) + 512 * 1024 + j[k].local, j[k].local, j[k].len, j[k].rows, j[k].lstep, j[k].lstep);
    list.push_back(W(COP_END));
    CHECK(at < 512 * 1024 && local <= CFG_KB * 1024);
    CHECK(run() == 0);
    CHECK(!memcmp(mem, want, sizeof mem));
  }
}
// The engines' buffers are separate: one load to some or all of them, a load to each, stores from each, more than the queues hold.
static void engines(int n) {
  static uint8_t local[CFG_CORES][4096];
  for (int i = 0; i < n; i++) {
    fill();
    for (int k = 0; k < 24; k++) {
      const uint32_t mask = cop->rng() & ((1u << CFG_CORES) - 1), at = R(0, 3000), len = R(1, 1000), from = R(0, 100000);       // 0: all
      list.push_back(uint64_t(COP_LOAD) << 56 | (P(mem) + from)), list.push_back(1ull << 48 | uint64_t(len) << 24 | at), list.push_back(uint64_t(mask) << 56);
      for (int c = 0; c < CFG_CORES; c++) if (!mask || mask >> c & 1) memcpy(local[c] + at, mem + from, len);
      if (!k) for (int c = 0; c < CFG_CORES; c++) {                                    // everything defined
        list.push_back(uint64_t(COP_LOAD) << 56 | (P(mem) + 4096 * unsigned(c))), list.push_back(1ull << 48 | 4096ull << 24), list.push_back(uint64_t(1u << c) << 56);
        memcpy(local[c], mem + 4096 * c, 4096);
      }
    }
    list.push_back(W(COP_WAIT, COP_LOADS));
    for (int k = 0; k < 20; k++) {
      const int c = int(R(0, CFG_CORES - 1));
      const uint32_t at = R(0, 3000), len = R(1, 1000), to = 200000 + 1100 * unsigned(k) + R(0, 99);
      list.push_back(uint64_t(COP_STORE) << 56 | (P(mem) + to)), list.push_back(1ull << 48 | uint64_t(len) << 24 | at);
      list.push_back(uint64_t(c || R(0, 1) ? 1u << c : 0) << 56);                                 // 0: the first one
      memcpy(want + to, local[c] + at, len);
    }
    list.push_back(W(COP_WAIT, COP_STORED)), list.push_back(W(COP_WAIT, COP_STORES)), list.push_back(W(COP_END));
    CHECK(run() == 0);
    CHECK(!memcmp(mem, want, sizeof mem));
  }
  for (int i = 0; i < n; i++) {                    // two buffers take turns: one is loaded again as soon as all stores but the last are done
    fill();
    const uint32_t len = R(1, 3000);
    for (int k = 0; k < 12; k++) {
      const uint32_t c = 1u << R(0, CFG_CORES - 1), at = 4096 * unsigned(k % 2), from = R(0, 100000), to = 200000 + 3003 * unsigned(k);
      if (k > 1) list.push_back(W(COP_WAIT, COP_STORED));
      list.push_back(uint64_t(COP_LOAD) << 56 | (P(mem) + from)), list.push_back(1ull << 48 | uint64_t(len) << 24 | at), list.push_back(0);
      list.push_back(W(COP_WAIT, COP_LOADS));
      list.push_back(uint64_t(COP_STORE) << 56 | (P(mem) + to)), list.push_back(1ull << 48 | uint64_t(len) << 24 | at), list.push_back(uint64_t(c) << 56);
      memcpy(want + to, want + from, len);
    }
    list.push_back(W(COP_END)), cop_check.run(list.data(), uint32_t(list.size()));
    CHECK(run() == 0);
    CHECK(!memcmp(mem, want, sizeof mem));
  }
}
// Random streams of jobs written directly to the engines' registers. What overlaps in one run is separated by WAITs in the other;
// the results must be the same: loading weights during the job before, halves of the weight buffer, keep, whole, WAIT masks.
struct Jobs {
  enum { N = CFG_N, WORDS = 1 << CFG_WAW, DATA = 32768, OUT = 2048 };
  uint32_t data, out;                              // local buffer: random data around the start of a bank, then an area per job
  uint32_t near(uint32_t size) { return R(0, 2) ? data + R(0, int(DATA - size)) : data + 16384 - R(1, int(std::min(size, 16384u))); }     // often across the start of a bank
  uint32_t param() { return data + 4 * R(0, (DATA - 2048) / 4); }
  void make(uint32_t* r, uint32_t to) {            // r[1..27]
    memset(r, 0, 128);
    const auto put = [&](int kh, int kw, int sh, int sw, int ih, int iw, int oh, int ow, int ic, int oc, int pt, int pl, int size, int dh = 1, int dw = 1) {
      const uint32_t row = uint32_t(iw * ic) + R(0, 9), pix = uint32_t(oc * size) + R(0, 5);
      r[2] = (near(uint32_t(ih) * row + 64) - uint32_t(pt) * row - uint32_t(pl * ic)) & 0xfffff, r[4] = to;
      r[9] = uint32_t(ih << 16 | iw), r[10] = uint32_t(oh << 16 | ow), r[11] = uint32_t(ic << 16 | oc), r[12] = uint32_t(kh << 24 | kw << 16 | sh << 8 | sw), r[13] = uint32_t(pt << 16 | pl);
      r[28] = uint32_t(dh << 16 | dw), r[29] = uint32_t(dw * ic), r[30] = pix * uint32_t(ow) + R(0, 5);
      r[14] = row * uint32_t(dh), r[15] = row * uint32_t(sh), r[16] = uint32_t(sw * ic), r[17] = pix, r[18] = uint32_t(kh * kw * ic);
    };
    const int kind = int(R(0, 9));
    int whole = 0;
    if (kind < 6) {                                // convolution (0-2), depthwise (3, 4), pooling (5)
      const int mode = kind < 3 ? 0 : kind < 5 ? 1 : 2;
      for (;;) {
        const bool tall = mode == 1 && !R(0, 4), share = mode == 1 && !R(0, 3), ones = mode == 1 && !R(0, 3), raw = mode != 2 && !R(0, 3), uni = !R(0, 2);
        const int ic = int(R(1, 3 * N)), oc = mode ? ic : int(R(1, 3 * N)), kh = int(tall ? R(1, 34) : R(1, 5)), kw = int(tall ? R(1, 10) : R(1, 5));
        const int sh = int(R(1, 3)), sw = int(R(1, 3)), ih = int(R(1, 12)), iw = int(R(1, 12)), oh = int(R(1, 5)), ow = int(R(1, 8));
        const int dh = mode < 2 && !R(0, 2) ? int(R(1, 5)) : 1, dw = mode < 2 && !R(0, 2) ? int(R(1, 5)) : 1;
        const bool plain = mode == 1 && ((dw > 1 && (sw > 1 || kh * std::min(dw, ow) > 32)) || !R(0, 5)), fast = mode == 1 && !share && !plain && kw <= 8 && kh <= 32;
        const int need = mode == 2 || ones ? 0 : (mode ? fast ? kh : kh * kw : kh * kw * ((ic + N - 1) / N)) * (share ? 1 : (oc + N - 1) / N);
        const int bytes = kh * kw * (share ? 8 : ic) * (mode ? 1 : oc);
        if (need > WORDS || bytes > 16000 || oh * (ow * (oc * (raw ? 4 : 1) + 5) + 5) > OUT || ih * (iw * ic + 9) > 16000) continue;
        put(kh, kw, sh, sw, ih, iw, oh, ow, ic, oc, int(R(0, (kh - 1) * dh)), int(R(0, (kw - 1) * dw)), raw ? 4 : 1, dh, dw);
        whole = need > WORDS / 2 || !R(0, 4);
        r[1] = uint32_t(mode | (R(0, 2) ? 0 : 8) | raw << 16 | ones << 17 | share << 18 | uni << 22 | whole << 24 | plain << 25), r[5] = near(uint32_t(bytes) + 64);
        break;
      }
      r[6] = param(), r[7] = param(), r[8] = param();
    } else if (kind < 9) {                         // sum of two tables, function table, product
      const int op = kind - 6;
      r[1] = 3u | (op == 1 ? 1u << 19 | uint32_t(R(0, 1)) << 20 : op == 2 ? 1u << 21 : 0), r[2] = near(OUT), r[3] = near(OUT), r[4] = to, r[5] = param(), r[19] = R(1, OUT);
    } else {                                       // copy, fill
      put(1, 1, 1, 1, 1, 1, int(R(1, 4)), int(R(1, 6)), 1, 1, 0, 0, 1);
      r[1] = 4u | R(0, 1) << 4 | R(0, 255) << 8, r[2] = near(4096), r[16] = R(0, 70), r[17] = R(0, 20), r[19] = R(1, 60), r[17] += r[19];
    }
    r[20] = cop->rng() & 0x1ff01ff, r[21] = (R(1, 127) << 8) | uint32_t(-int(R(1, 128)) & 255), r[22] = 1u << 30 | cop->rng() >> 3, r[23] = uint32_t(-int(R(0, 12))) & 63;
    r[24] = 1u << 30 | cop->rng() >> 3, r[25] = 1u << 30 | cop->rng() >> 3;
    r[26] = R(0, 20) << 24 | (uint32_t(-int(R(0, 8))) & 63) << 16 | (cop->rng() & 511), r[27] = (uint32_t(-int(R(0, 8))) & 63) << 16 | (cop->rng() & 511);
  }
};
static void streams(int n) {
  static uint8_t first[sizeof mem], start[sizeof mem];
  Jobs g;
  const uint32_t bank = CFG_KB * 1024 / CFG_BANKS;
  g.data = bank > 16384 ? bank - 16384 : 0, g.out = g.data + Jobs::DATA;
  for (int i = 0; i < n; i++) {
    fill(), memcpy(start, mem, sizeof mem);
    std::vector<uint64_t> together, apart;
    const auto both = [&](uint64_t w) { together.push_back(w), apart.push_back(w); };
    both(uint64_t(COP_LOAD) << 56 | P(mem)), both(1ull << 48 | uint64_t(Jobs::DATA + 8 * Jobs::OUT) << 24 | g.data), both(0), both(W(COP_WAIT, COP_LOADS));
    uint32_t last[CFG_CORES][32] = {}, at[CFG_CORES] = {}, to_mem = 512 * 1024;
    bool any[CFG_CORES] = {};
    std::string what;                              // for the message if the runs differ
    const auto save = [&](int c, uint32_t area) {  // the output area of a job, right after the WAIT that allows it
      if (area < at[c]) what += "  at " + std::to_string(to_mem) + ": engine " + std::to_string(c) + " job " + std::to_string(area) + "\n";
      both(uint64_t(COP_STORE) << 56 | (P(mem) + to_mem)), both(1ull << 48 | uint64_t(Jobs::OUT) << 24 | (g.out + area * Jobs::OUT)), both(uint64_t(1u << c) << 56), to_mem += Jobs::OUT + 5;
    };
    for (int k = int(R(4, 12)); k; k--) {
      const int c = int(R(0, CFG_CORES - 1));
      if (at[c] == 8) continue;
      uint32_t r[32], *p = last[c];
      const uint32_t area = at[c]++, to = g.out + area * Jobs::OUT, mode = p[1] & 7;
      if (any[c] && mode != 4 && !R(0, 2)) {       // once more with the same weights or tables
        memcpy(r, p, sizeof r), r[1] |= 1u << 23, r[4] = to;
        if (mode == 3) r[2] = g.near(Jobs::OUT), r[19] = R(1, Jobs::OUT); else r[2] = (r[2] + R(0, 1)) & 0xfffff;
      } else g.make(r, to);
      for (uint32_t q = 1; q < 31; q++) if (!any[c] || r[q] != p[q]) both(W(COP_REG, uint64_t(1u << c) << 40 | uint64_t(q) << 32 | r[q]));
      memcpy(p, r, sizeof r), any[c] = true;
      char text[500];
      int m = snprintf(text, sizeof text, "  engine %d job %u:", c, area);
      for (int q = 1; q < 31; q++) m += snprintf(text + m, sizeof text - size_t(m), " %x", r[q]);
      what += std::string(text) + "\n";
      both(W(COP_REG, uint64_t(1u << c) << 40 | 1)), apart.push_back(W(COP_WAIT, COP_CORE));
      const uint32_t then = R(0, 3);
      if (then == 0) both(W(COP_WAIT, uint64_t(1u << c) << 40 | COP_CORE)), save(c, area);
      if (then == 1 && area) both(W(COP_WAIT, uint64_t(1u << c) << 40 | COP_SLOT)), save(c, area - 1);
    }
    both(W(COP_WAIT, COP_CORE));
    for (int c = 0; c < CFG_CORES; c++) for (uint32_t a = 0; a < 8; a++) save(c, a);
    both(W(COP_END));
    list = apart, cop_check.run(list.data(), uint32_t(list.size()));
    CHECK(run() == 0);
    memcpy(first, mem, sizeof mem), memcpy(mem, start, sizeof mem);
    list = together, cop_check.run(list.data(), uint32_t(list.size()));
    CHECK(run() == 0);
    if (memcmp(mem, first, sizeof mem)) { size_t d = 0; while (mem[d] == first[d]) d++; printf("stream %d differs at %zu\n%s", i, d, what.c_str());
      for (size_t q = d & ~size_t(7), k = 0; q < sizeof mem && k < 24; q++) if (mem[q] != first[q]) printf("  %zu: apart %02x together %02x before %02x\n", q, first[q], mem[q], start[q]), k++; }
    CHECK(!memcmp(mem, first, sizeof mem));
  }
}
static void faults() {
  fill();
  const uint64_t base = P(mem) + 65536, size = 10000;
  cop->region(1, base, size);
  CHECK(copy_1k(1, size - 1024, 0) == 0);          // up to the last byte
  memcpy(want + 65536, want + 65536 + size - 1024, 1024);
  CHECK(!memcmp(mem, want, sizeof mem));
  CHECK(copy_1k(1, size - 1023, 0) == COP_E_REGION);
  CHECK(copy_1k(1, 0, size - 1000) == COP_E_REGION);
  CHECK(copy_1k(1, uint64_t(-8), 0) == COP_E_REGION);
  CHECK(copy_1k(2, 0, 0) == COP_E_REGION);         // never set
  CHECK(copy_1k(5, 0, 0) == COP_E_REGION);         // does not exist
  move(COP_STORE, 1, 0, 0, 100, 200, 60, 0), list.push_back(W(COP_END));     // leaves the region after some rows
  CHECK(run() == COP_E_REGION);
  for (size_t i = 65536 + size; i < sizeof mem; i++) CHECK(mem[i] == want[i]);
  for (size_t i = 0; i < 65536; i++) CHECK(mem[i] == want[i]);
  fill();                                          // empty blocks: nothing is moved, wherever they are
  for (int op : {COP_LOAD, COP_STORE}) for (uint64_t off : {uint64_t(0), uint64_t(8), uint64_t(3), size + 5000}) move(op, 1, off, 0, 0, 3, 64, 64), move(op, 1, off, 0, 100, 0, 64, 64);
  list.push_back(W(COP_WAIT, COP_LOADS)), list.push_back(W(COP_WAIT, COP_STORES)), list.push_back(W(COP_END));
  CHECK(run() == 0 && cop->rd(COP_WORDS_IN) == 0 && cop->rd(COP_WORDS_OUT) == 0 && !memcmp(mem, want, sizeof mem));
  for (int i = 0; i < 40; i++) {                   // a queue of transfers, one of them leaves the region: those before it are done, those after it are not
    const int bad = int(R(0, 6)), n = 8;
    const uint32_t op = i % 2 ? COP_LOAD : COP_STORE;
    fill();
    cop->region(1, base, size);
    list.clear();
    move(COP_LOAD, 0, P(mem) + 200000, 0, 16000, 1, 0, 0), list.push_back(W(COP_WAIT, COP_ALL));
    uint32_t len[n];
    for (int k = 0; k < n; k++) len[k] = uint32_t(R(1, 1000)), move(op, 1, k == bad ? size - len[k] + 1 : uint64_t(k) * 1111, uint32_t(k) * 2000, len[k], 1, 0, 0);
    list.push_back(W(COP_END));
    CHECK(run() == COP_E_REGION);
    list.clear();
    move(COP_STORE, 0, P(mem) + 300000, 0, 16000, 1, 0, 0), list.push_back(W(COP_END));
    CHECK(run() == 0);
    memcpy(want + 300000, want + 200000, 16000);
    for (int k = 0; k < bad; k++)
      if (op == COP_STORE) memcpy(want + 65536 + k * 1111, want + 200000 + k * 2000, len[k]); else memcpy(want + 300000 + k * 2000, want + 65536 + k * 1111, len[k]);
    CHECK(!memcmp(mem, want, sizeof mem));
  }
  fill();
  cop->bad_lo = P(mem) + 300000 / 32 * 32, cop->bad_hi = cop->bad_lo + 4096;    // the memory answers with an error
  CHECK(copy_1k(0, cop->bad_lo - 512, P(mem)) == COP_E_READ);
  fill();
  CHECK(copy_1k(0, P(mem), cop->bad_lo - 512) == COP_E_WRITE);
  cop->bad_lo = cop->bad_hi = 0;
  list = {W(COP_NOP), W(7), W(COP_END)};
  CHECK(run() == COP_E_OPCODE);
  list = {W(COP_NOP), W(COP_NOP)};
  CHECK(run() == COP_E_SHORT);
  list = {W(COP_LOAD), 0};
  CHECK(run() == COP_E_SHORT);
  alignas(64) static uint64_t odd[16];             // a list has to start at a whole AXI word
  for (auto& w : odd) w = W(COP_NOP);
  odd[15] = W(COP_END);
  for (int k = 0; k < 8; k++) CHECK((cop->start(odd + k, uint32_t(16 - k), true), cop->finish()) == (k * 8 % CFG_XB ? COP_E_LIST : 0));
  cop->wr(COP_AXI, cop->attr = 0x2f);              // attributes of all accesses, for example for a cache-coherent port
  fill();
  CHECK(copy_1k(0, P(mem) + 5, P(mem) + 200003) == 0);
  list.assign(5000, W(COP_NOP)), cop->start(list.data(), 5000);
  cop->wr(COP_AXI, 0x23), cop->wr(COP_STATUS, 1);  // not while it is busy
  CHECK(cop->finish() == COP_E_ABORT && cop->rd(COP_AXI) == 0x2f);
  cop->wr(COP_AXI, cop->attr = 0x23);
  list.assign(5000, W(COP_NOP));                   // stop in the middle; the doorbell is ignored while busy
  cop->start(list.data(), 5000);
  cop->wr(COP_DOORBELL, 3);
  CHECK(cop->rd(COP_STATUS) & 1);
  cop->wr(COP_STATUS, 1);
  CHECK(cop->finish() == COP_E_ABORT);
  fill();                                          // and it still works
  CHECK(copy_1k(0, P(mem) + 5, P(mem) + 200003) == 0);
  memcpy(want + 200003, want + 5, 1024);
  CHECK(!memcmp(mem, want, sizeof mem));
}
// Convolution, sum, pooling, table and copy, each using the result of the one before: one list or one list per operator.
static void chains(int n) {
  for (int i = 0; i < n; i++) {
    const int h = int(R(4, 40)), w = int(R(4, 40)), ic = int(R(1, 24)), oc = int(R(1, 40));
    static int32_t bias[64], mult[64], shift[64], table[256];
    for (int k = 0; k < 64; k++) bias[k] = int32_t(R(0, 4000)) - 2000, mult[k] = int32_t(1u << 30 | cop->rng() >> 3), shift[k] = -int(R(5, 9));
    for (int k = 0; k < 256; k++) table[k] = int32_t(R(0, 255)) - 128;
    fill();
    const auto all = [&](uint8_t* base) {
      int8_t* m = reinterpret_cast<int8_t*>(base);
      int8_t *in = m, *wt = m + 50000, *a = m + 100003, *b = m + 200001, *c = m + 300007, *d = m + 400002;
      npu_conv_t v = {};
      v.in = in, v.weights = wt, v.out = a, v.bias = bias, v.mult = mult, v.shift = shift, v.in_h = v.out_h = h, v.in_w = v.out_w = w, v.in_c = ic, v.out_c = oc;
      v.k_h = v.k_w = 3, v.s_h = v.s_w = v.pad_t = v.pad_l = 1, v.in_off = 5, v.out_off = -3, v.act_min = -128, v.act_max = 127;
      npu_add_t s = {a, a, b, h * w * oc, 3, 4, 5, 1 << 30, 1 << 30, 1 << 30, 0, 0, -18, 20, -128, 127};
      npu_conv_t q = {};
      q.in = b, q.out = c, q.in_h = h, q.in_w = w, q.in_c = q.out_c = oc, q.out_h = h / 2, q.out_w = w / 2, q.k_h = q.k_w = q.s_h = q.s_w = 2, q.act_min = -128, q.act_max = 127;
      CHECK(!npu_conv(&v) && !npu_add(&s) && !npu_maxpool(&q) && !npu_lut(c, d, (h / 2) * (w / 2) * oc, table) && !npu_copy(d, a, oc, (h / 2) * (w / 2), oc, oc + 3));
    };
    cop_limits(0);
    npu_batch(0), all(want);
    const uint64_t lists = cop->lists;
    const bool small = i % 2;                      // little of the local buffer: many parts, more than one list
    if (small) cop_limits(uint32_t(cop->rng()));
    npu_batch(1), npu_batch(1), all(mem);
    CHECK(npu_batch(0) == 0 && (small || cop->lists == lists));          // the inner batch does not end the outer one
    CHECK(npu_batch(0) == 0 && (small || cop->lists == lists + 1));
    CHECK(!memcmp(mem, want, sizeof mem));
  }
}
// A region starts at any byte. Nothing outside it changes, also in the AXI words at its ends.
static void bases(int n) {
  static uint8_t row[1000];
  for (int i = 0; i < n; i++) {
    fill();
    const uint32_t at = 65536 + R(0, 200), size = R(3000, 20000), len = R(1, 1000), from = R(0, int(size - len)), to = R(0, int(size - len)), local = R(0, 40);
    cop->region(1, P(mem) + at, size);
    move(COP_LOAD, 1, from, local, len, 1, 0, 0), list.push_back(W(COP_WAIT, COP_LOADS)), move(COP_STORE, 1, to, local, len, 1, 0, 0), list.push_back(W(COP_END));
    memcpy(row, want + at + from, len), memcpy(want + at + to, row, len);
    CHECK(run() == 0);
    CHECK(!memcmp(mem, want, sizeof mem));
  }
  cop->region(1, 0, 0);
}
static void setup() { cop->region(0, 0, (uint64_t(1) << 48) - 1), cop->wr(COP_IRQ_ENABLE, COP_IRQ_DONE | COP_IRQ_ERROR); }
// Stop or reset it at any moment, whatever it is doing: jobs with random parameters (some would take hours), transfers without end. Afterwards it works as before.
static void stops(int n) {
  for (int i = 0; i < n; i++) {
    fill();
    const uint32_t safe = 262144;                  // the stores may change these bytes
    cop->region(1, P(mem) + 524288 + R(0, 63), safe), cop->region(2, P(mem), 524288);
    for (int k = int(R(1, 60)); k; k--) switch (R(0, 5)) {
      case 0: case 1: {
        const uint64_t e = R(0, 2) ? 1u << R(0, CFG_CORES - 1) : 0;
        for (uint64_t q = 1; q < 31; q++) if (R(0, 3)) list.push_back(W(COP_REG, e << 40 | q << 32 | uint32_t(cop->rng() >> R(0, 24))));
        list.push_back(W(COP_REG, e << 40 | 1));
        break;
      }
      case 2: move(COP_LOAD, 2, R(0, 200000), R(0, 65535), R(1, 60000), R(0, 1) ? 65535 : 3, 0, int32_t(R(0, 99))); break;
      case 3: move(COP_STORE, 1, R(0, 200000), R(0, 65535), R(1, 60000), R(0, 1) ? 65535 : 3, 0, int32_t(R(0, 99))); break;
      case 4: move(R(0, 1) ? COP_LOAD : COP_STORE, 1, R(0, 200000), R(0, 65535), R(1, 90), R(1, 100), int32_t(R(0, 300)), int32_t(R(0, 99))); break;
      case 5: list.push_back(W(COP_WAIT, uint64_t(R(0, 255)) << 40 | R(0, 31))); break;
    }
    list.push_back(W(COP_END));
    cop->start(list.data(), uint32_t(list.size()));
    for (int k = int(R(0, R(0, 2) ? 400 : 20000)); k; k--) cop->tick();
    if (R(0, 2)) {
      const uint64_t t0 = cop->now;
      cop->wr(COP_STATUS, 1);
      const int e = cop->finish(200000);           // all bursts under way end, however slow the memory
      CHECK(e == COP_E_ABORT || e == COP_E_REGION || e == 0);
      if (!cop->random) CHECK(cop->now - t0 < 2400 + 40 * CFG_MAXB);      // the words of 16 bursts in each direction
    } else {
      cop->reset(R(0, 1) ? 1 : int(R(2, 20)));     // one cycle: nothing may be left that a second one would have cleared
      CHECK(cop->rd(COP_STATUS) == 0 && cop->rd(COP_IRQ_STATUS) == 0 && cop->rd(COP_IRQ_ENABLE) == 0 && cop->rd(COP_REGION + 8) == 0 && !cop->t.irq_o);
      setup();
    }
    list.clear();
    for (size_t k = 0; k < sizeof mem; k++) if (k < 524288 || k >= 524288 + 63 + safe) CHECK(mem[k] == want[k]);
    if (i % 2) chains(1); else streams(1);         // the first of two equal runs would show what is left
  }
  cop_limits(0), cop->region(1, 0, 0), cop->region(2, 0, 0);
}
// A reset of one cycle at every single cycle of a short list with a LOAD, a STORE, a signal and the end: nothing of it may be left.
static void resets() {
  fill();
  int at = 0;
  for (int over = 0; over < 4; at++) {
    cop->region(1, P(mem), sizeof mem), cop->wr(COP_IRQ_ENABLE, COP_IRQ_DONE | COP_IRQ_ERROR);
    move(COP_LOAD, 1, 0, 0, 64, 2, 64, 64), list.push_back(W(COP_WAIT, COP_LOADS)), move(COP_STORE, 1, 0, 0, 64, 2, 64, 64);
    list.push_back(W(COP_SIGNAL, uint64_t(1) << 32 | 7)), list.push_back(W(COP_END));
    cop->start(list.data(), uint32_t(list.size()));
    for (int k = at; k; k--) cop->tick();
    over = cop->t.irq_o ? over + 1 : 0;
    cop->reset(1);
    const uint32_t left[5] = {cop->rd(COP_STATUS), cop->rd(COP_IRQ_STATUS), cop->rd(COP_IRQ_ENABLE), cop->rd(COP_REGION + 24), cop->rd(COP_FENCE)};
    for (int k = 0; k < 5; k++) if (left[k]) printf("reset after %d cycles: left %x in register %d\n", at, left[k], k), fflush(stdout), exit(1);
    list.clear();
    CHECK(at < 100000);
  }
  CHECK(!memcmp(mem, want, sizeof mem));           // the STORE writes what the LOAD has read
  setup();
}
int main(int argc, char** argv) {
  const int seed = argc > 1 ? atoi(argv[1]) : 1;
  cop_open(seed % 2, unsigned(seed));
  if (argc > 2 && argv[2][0] == 'r') return resets(), puts("PASS"), 0;
  if (argc > 3) return bases(argv[2][0] == 'b' ? atoi(argv[3]) : 0), stops(argv[2][0] == 's' ? atoi(argv[3]) : 0), puts("PASS"), 0;
  if (argc > 2) { streams(atoi(argv[2])); return puts("streams: PASS"), 0; }
  registers(), signals(), transfers(150), bases(150), engines(40), streams(50), faults(), chains(40), stops(60), resets(), signals();
  printf("%llu jobs, %llu range checks, no races\n", (unsigned long long)cop_check.jobs, (unsigned long long)cop_check.checks);
  printf("coprocessor: registers, interrupts, 150 transfers, 150 region bases, 50 job streams, faults, 40 chains, 60 stops: PASS (seed %d, %llu bursts)\n", seed, (unsigned long long)cop->bursts);
  return 0;
}
