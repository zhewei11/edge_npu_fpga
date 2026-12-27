// SPDX-License-Identifier: Apache-2.0
// The Verilated coprocessor (rtl/cop/npu_cop.v, any size) with a host and a DRAM around it. The DRAM is this process's own memory: an AXI address
// is a pointer. Checks the AXI rules a memory controller relies on. Implements the platform hooks of npu_cop.h.
//   random: any latency, order between IDs, gaps and back-pressure; every 1500 cycles reads and writes become faster or slower. The host's
//   register accesses have any order and gaps.   Otherwise: `latency` cycles, then a word per cycle.
//   order: what the memory may do with writes under the AXI rules. The tests use all three.
// With -DNPU_DMA_SECTION the NPU reaches only the section npu_dma (npu.h) and what the program names with cop_allow(), as in a Linux process.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>
#include "Vnpu_cop.h"
#include "cop_check.h"
#include "npu_cop.h"
#include "verilated.h"
#if VM_COVERAGE
#include "verilated_cov.h"
#endif

#ifndef CFG_MAXB
#define CFG_MAXB 16
#endif
struct CopModel {
  Vnpu_cop t;
  enum { BUS = sizeof(Vnpu_cop::m_axi_rdata) };    // bytes per AXI word
  bool random = false;
  int latency = 40;
  uint64_t now = 0, bad_lo = 0, bad_hi = 0;        // accesses to [bad_lo, bad_hi) fail
  uint64_t bursts = 0, beats_r = 0, beats_w = 0, lists = 0, cycles = 0, core = 0, longest = 0;
  uint32_t data_r = 0, data_w = 0;                 // words of this list's transfers
  std::mt19937 rng{12345};
  struct { int ar = 60, r = 75, aw = 60, w = 70, r_late = 60, b_late = 60; } speed;      // percent, percent, .., cycles, cycles
  struct Burst { uint64_t a; int n; uint64_t at; };
  struct Beat { uint8_t d[BUS]; uint32_t strb; bool last; };
  std::deque<Burst> rq[2], wq;
  std::deque<Beat> wd;                             // write data whose address has not come yet
  enum { AW_FIRST, AW_WITH_W, W_ANY } order = AW_FIRST;      // what the memory accepts: data after its address; an address only when there is data; anything
  uint64_t stuck = 0, fail_at = ~0ull, failures = 0;         // the word (read or written) that gets an error as its answer
  int attr = 0x23;                                 // AxPROT, AxCACHE expected
  uint8_t* dram = nullptr;                         // os/qemu: the DRAM is an array of dram_size bytes that starts at address 0
  uint64_t dram_size = 0;
  void (*touched)(uint64_t a, uint32_t n, int write) = nullptr;                          // called for every word
  std::deque<std::pair<uint64_t, int>> bq;
  int cur = -1, last_id = 0;                       // ID on the read channel
  struct Held { bool on = false; uint64_t a = 0, rest = 0; } held_ar, held_aw, held_w;            // requests that were not accepted yet
  uint8_t held_data[BUS];
  bool wbad = false;

  struct Mark { uint32_t word; int op, what; };
  std::deque<Mark> marks;                          // COP_TRACE
  CopModel() {
    t.aclk = 0, t.aresetn = 0, t.s_axi_bready = 1, t.s_axi_rready = 1, t.s_axi_awvalid = t.s_axi_wvalid = t.s_axi_arvalid = 0;
    for (int i = 0; i < 5; i++) tick();
    t.aresetn = 1, tick();
  }
  // Reset of the coprocessor and of what connects it to the memory, at any time.
  void reset(int cycles) {
    t.aresetn = 0, t.s_axi_awvalid = t.s_axi_wvalid = t.s_axi_arvalid = 0;
    for (auto& q : rq) q.clear();
    wq.clear(), wd.clear(), bq.clear(), cur = -1, wbad = false, held_ar = held_aw = held_w = {}, marks.clear();
    while (cycles--) tick();
    t.aresetn = 1, tick();
  }
  [[noreturn]] void die(const char* what) { printf("AXI: %s at cycle %llu\n", what, (unsigned long long)now); fflush(stdout); exit(2); }
  bool chance(int percent) { return !random || int(rng() % 100) < percent; }
  uint64_t when(int late) { return now + uint64_t(random ? 1 + rng() % unsigned(late) : unsigned(latency)); }
  void new_speed() {
    static const int p[4] = {8, 40, 75, 100}, l[4] = {2, 30, 100, 700};
    const auto any = [&](const int* t) { return t[rng() & 3]; };
    speed = {any(p), any(p), any(p), any(p), any(l), any(l)};
  }
  uint8_t* at(uint64_t a) const { return dram ? dram + a : reinterpret_cast<uint8_t*>(a); }
  bool bad(uint64_t a) {                           // once per word
    if ((a >= bad_lo && a < bad_hi) || (dram && a + BUS > dram_size)) return true;
    if (beats_r + beats_w < fail_at) return false;
    return fail_at = ~0ull, failures++, true;
  }
  void burst_ok(uint64_t a, int n, int size, int type) {
    if (a % BUS) die("unaligned burst");
    if (1 << size != BUS || type != 1 || n > CFG_MAXB) die("burst type");
    if ((a & 4095) + uint64_t(n) * BUS > 4096) die("burst crosses a 4 KB boundary");
    bursts++;
  }
  void tick() {
    // what the memory drives in this cycle
    if (random && now % 1500 == 0) new_speed();
    t.m_axi_arready = chance(speed.ar), t.m_axi_awready = chance(speed.aw) && (order != AW_WITH_W || t.m_axi_wvalid);
    t.m_axi_wready = (!wq.empty() || order == W_ANY) && chance(speed.w);
    if (cur < 0) {
      const auto ready = [&](int id) { return !rq[id].empty() && rq[id].front().at <= now; };
      const int first = random ? int(rng() & 1) : last_id;           // random: words of the two IDs are mixed
      if (chance(speed.r)) cur = ready(first) ? first : ready(!first) ? !first : -1;
    }
    t.m_axi_rvalid = cur >= 0;
    if (cur >= 0) {
      const Burst& b = rq[cur].front();
      const bool error = bad(b.a);
      if (error) memset(&t.m_axi_rdata, 0xba, BUS);
      else memcpy(&t.m_axi_rdata, at(b.a), BUS);
      t.m_axi_rid = cur, t.m_axi_rresp = error ? 2 : 0, t.m_axi_rlast = b.n == 1;
    } else memset(&t.m_axi_rdata, random ? int(rng() & 255) : 0, BUS), t.m_axi_rlast = random;    // meaningless without rvalid
    t.m_axi_bvalid = !bq.empty() && bq.front().first <= now;
    t.m_axi_bresp = t.m_axi_bvalid ? bq.front().second : 0;
    t.aclk = 0, t.eval();
    // a request that was not accepted must not change
    const auto changed = [](const Held& h, bool valid, uint64_t a, uint64_t rest) { return h.on && (!valid || a != h.a || rest != h.rest); };
    const uint64_t ar = uint64_t(t.m_axi_arlen) << 32 | t.m_axi_arid << 16 | t.m_axi_arsize << 12 | t.m_axi_arburst << 8 | t.m_axi_arprot << 4 | t.m_axi_arcache;
    const uint64_t aw = uint64_t(t.m_axi_awlen) << 32 | t.m_axi_awid << 16 | t.m_axi_awsize << 12 | t.m_axi_awburst << 8 | t.m_axi_awprot << 4 | t.m_axi_awcache;
    if (changed(held_ar, t.m_axi_arvalid, t.m_axi_araddr, ar)) die("AR changed");
    if (changed(held_aw, t.m_axi_awvalid, t.m_axi_awaddr, aw)) die("AW changed");
    if (changed(held_w, t.m_axi_wvalid, t.m_axi_wstrb, t.m_axi_wlast) || (held_w.on && memcmp(&t.m_axi_wdata, held_data, BUS))) die("W changed");
    held_ar = {t.aresetn && t.m_axi_arvalid && !t.m_axi_arready, t.m_axi_araddr, ar};
    held_aw = {t.aresetn && t.m_axi_awvalid && !t.m_axi_awready, t.m_axi_awaddr, aw};
    held_w = {t.aresetn && t.m_axi_wvalid && !t.m_axi_wready, t.m_axi_wstrb, t.m_axi_wlast}, memcpy(held_data, &t.m_axi_wdata, BUS);
    if (t.aresetn) {
      if (t.m_axi_rvalid) {
        if (!t.m_axi_rready) die("RREADY low");
        Burst& b = rq[cur].front();
        if (touched) touched(b.a, BUS, 0);
        b.a += BUS, beats_r++, last_id = cur, data_r += cur == 1;
        if (!--b.n) rq[cur].pop_front();
        cur = -1;
      }
      if (t.m_axi_bvalid) bq.pop_front();
      if (t.m_axi_wvalid && t.m_axi_wready) {
        Beat d;
        memcpy(d.d, &t.m_axi_wdata, BUS), d.strb = t.m_axi_wstrb, d.last = t.m_axi_wlast;
        wd.push_back(d), beats_w++, data_w++;
      }
      if (t.m_axi_arvalid && t.m_axi_arready && (t.m_axi_arprot << 4 | t.m_axi_arcache) != attr) die("AR attributes");
      if (t.m_axi_awvalid && t.m_axi_awready && (t.m_axi_awprot << 4 | t.m_axi_awcache) != attr) die("AW attributes");
      if (t.m_axi_arvalid && t.m_axi_arready) burst_ok(t.m_axi_araddr, t.m_axi_arlen + 1, t.m_axi_arsize, t.m_axi_arburst), rq[t.m_axi_arid].push_back({t.m_axi_araddr, t.m_axi_arlen + 1, when(speed.r_late)});
      if (t.m_axi_awvalid && t.m_axi_awready) burst_ok(t.m_axi_awaddr, t.m_axi_awlen + 1, t.m_axi_awsize, t.m_axi_awburst), wq.push_back({t.m_axi_awaddr, t.m_axi_awlen + 1, 0});
      for (; !wq.empty() && !wd.empty(); wd.pop_front()) {
        Burst& b = wq.front();
        const Beat& d = wd.front();
        if (d.last != (b.n == 1)) die("WLAST");
        if (bad(b.a)) wbad = true;
        else for (int i = 0; i < BUS; i++) if (d.strb >> i & 1) at(b.a)[i] = d.d[i];
        if (touched && d.strb) touched(b.a, BUS, 1);
        b.a += BUS;
        if (!--b.n) wq.pop_front(), bq.push_back({when(speed.b_late), wbad ? 2 : 0}), wbad = false;
      }
      stuck = (t.m_axi_awvalid && !t.m_axi_awready) || (t.m_axi_wvalid && !t.m_axi_wready) || (t.m_axi_arvalid && !t.m_axi_arready) ? stuck + 1 : 0;
      if (stuck > 100000) die("each side waits for the other");
    }
    t.aclk = 1, t.eval(), now++;
  }
  bool quiet() const { return rq[0].empty() && rq[1].empty() && wq.empty() && wd.empty() && bq.empty(); }

  // ---- the host
  int late(int most) { return random && rng() % 4 == 0 ? int(rng() % unsigned(most)) : 0; }
  void wr(uint32_t a, uint32_t v, int strobes = 15) {
    int aw = late(6), w = late(6), b = late(9), wait = 0;                        // cycles until each channel is ready
    bool aw_done = false, w_done = false, b_done = false;
    t.s_axi_awaddr = a, t.s_axi_wdata = v, t.s_axi_wstrb = strobes, t.s_axi_bready = 0;
    while (!b_done) {
      if (!aw_done && aw-- <= 0) t.s_axi_awvalid = 1;
      if (!w_done && w-- <= 0) t.s_axi_wvalid = 1;
      if (aw_done && w_done && b-- <= 0) t.s_axi_bready = 1;
      t.aclk = 0, t.eval();
      const bool x = t.s_axi_awvalid && t.s_axi_awready, y = t.s_axi_wvalid && t.s_axi_wready;
      b_done = t.s_axi_bvalid && t.s_axi_bready;
      if (t.s_axi_bvalid && !(aw_done && w_done)) die("write response before the write");
      if (b_done && t.s_axi_bresp) die("write response");
      tick();
      if (x) aw_done = true, t.s_axi_awvalid = 0, t.s_axi_awaddr = uint32_t(rng()) & 0xffc;
      if (y) w_done = true, t.s_axi_wvalid = 0, t.s_axi_wdata = uint32_t(rng());
      if (++wait > 1000) die("register write not accepted");
    }
    t.s_axi_bready = 1;
  }
  uint32_t rd(uint32_t a) {
    int r = late(9), wait = 0;
    uint32_t v = 0;
    bool ar_done = false, done = false;
    t.s_axi_araddr = a, t.s_axi_arvalid = 1, t.s_axi_rready = 0;
    while (!done) {
      if (ar_done && r-- <= 0) t.s_axi_rready = 1;
      t.aclk = 0, t.eval();
      const bool x = t.s_axi_arvalid && t.s_axi_arready;
      done = t.s_axi_rvalid && t.s_axi_rready, v = t.s_axi_rdata;
      tick();
      if (x) ar_done = true, t.s_axi_arvalid = 0;
      if (++wait > 1000) die("register read not accepted");
    }
    return t.s_axi_rready = 1, v;
  }
  void region(int r, uint64_t base, uint64_t size) {
    const uint32_t a = COP_REGION + 16u * uint32_t(r);
    wr(a, uint32_t(base)), wr(a + 4, uint32_t(base >> 32)), wr(a + 8, uint32_t(size)), wr(a + 12, uint32_t(size >> 32));
  }
  void start(const uint64_t* list, uint32_t words, bool here = false) {
    static std::vector<uint64_t> room;
    if (reinterpret_cast<uint64_t>(list) % 64 && !here) {     // a list starts at a whole AXI word; the driver's always does
      room.assign(words + 8, 0);
      uint64_t* p = room.data();
      while (reinterpret_cast<uint64_t>(p) % 64) p++;
      memcpy(p, list, words * 8ul), list = p;
    }
    const uint64_t a = reinterpret_cast<uint64_t>(list);
    data_r = data_w = 0;
    wr(COP_LIST_LO, uint32_t(a)), wr(COP_LIST_HI, uint32_t(a >> 32)), wr(COP_DOORBELL, words);
  }
  // Until the interrupt; returns the error code.
  int finish(uint64_t limit = 400000000) {
    const uint64_t t0 = now;
    for (; !t.irq_o; tick()) {
      if (now - t0 > limit) die("no interrupt");
      if (!marks.empty() && now % 8 == 0) for (const uint32_t n = rd(COP_COUNT); !marks.empty() && marks.front().word <= n; marks.pop_front())
        printf("trace %llu op %d %d busy %u\n", (unsigned long long)(cycles + now - t0), marks.front().op, marks.front().what, rd(COP_CORE_CYCLES));
    }
    marks.clear();
    if (!quiet()) die("interrupt before the last transfer has ended");
    const uint32_t irq = rd(COP_IRQ_STATUS), status = rd(COP_STATUS);
    if (status & 15) die("busy after the interrupt");
    if (!(irq & COP_IRQ_ERROR) != !(status >> 8 & 15) || !(irq & COP_IRQ_ERROR) == !(irq & COP_IRQ_DONE)) die("interrupt status");
    wr(COP_IRQ_STATUS, irq);
    if (t.irq_o) die("interrupt not cleared");
    if (!(status >> 8 & 15) && (rd(COP_WORDS_IN) != data_r || rd(COP_WORDS_OUT) != data_w)) die("word counters");
    const uint64_t took = rd(COP_CYCLES);
    lists++, cycles += took, core += rd(COP_CORE_CYCLES), longest = took > longest ? took : longest;
    return int(status >> 8 & 15);
  }
};

#ifdef COP_TEST
extern "C" uint32_t cop_local, cop_part, cop_side;                            // npu_cop.c
static void cop_limits(uint32_t r) {                                          // before every test: often little of the local buffer
  cop_local = r & 3 ? 2048u << (r >> 2 & 7) : 1u << 30;                       // 2 KB .. 256 KB, or all
  cop_part = 64u << (r >> 5 & 3) * 2, cop_side = 128u << (r >> 7 & 3) * 3;    // 64 .. 4096, 128 .. 65536
  if (!r) cop_part = 16384, cop_side = 65536;                                 // 0: as in the product
}
#endif
#ifdef COP_HOOKS
static CopModel* cop;
static CopCheck cop_check;                         // every list is also checked for races, whatever the timing
static bool cop_core;                              // report the engines' cycles instead of all
static bool cop_off;                               // as if there were no NPU
static bool cop_null;                              // lists are written but not run: to measure the host's work
static uint64_t cop_words;                         // command words so far
static void cop_open(bool random, unsigned seed) {
  Verilated::randReset(2), Verilated::randSeed(int(seed) + 1);                 // registers and memories start with random contents
#if VM_COVERAGE
  atexit([] { VerilatedCov::write(getenv("COP_COVERAGE") ? getenv("COP_COVERAGE") : "coverage.dat"); });
#endif
  cop = new CopModel, cop->random = random, cop->rng.seed(seed);
#ifdef COP_TEST
  cop->order = decltype(cop->order)(seed % 3);
#endif
  cop->region(0, 0, (uint64_t(1) << 48) - 1), cop->wr(COP_IRQ_ENABLE, COP_IRQ_DONE | COP_IRQ_ERROR);
  cop_check.init(cop->rd(COP_CONFIG), cop->rd(COP_CONFIG2));
}
#ifdef NPU_DMA_SECTION
#ifdef __APPLE__
extern char dma_from __asm("section$start$__DATA$npu_dma"), dma_to __asm("section$end$__DATA$npu_dma");
#else
extern char dma_from __asm("__start_npu_dma"), dma_to __asm("__stop_npu_dma");
#endif
static std::vector<std::pair<const char*, const char*>> cop_memory;
static uint64_t cop_refused;
static void cop_allow(const void* p, size_t n) { cop_memory.push_back({static_cast<const char*>(p), static_cast<const char*>(p) + n}); }
static bool cop_reaches(const void* p) {
  const char* const c = static_cast<const char*>(p);
  if (c >= &dma_from && c < &dma_to) return true;
  for (const auto& m : cop_memory) if (c >= m.first && c < m.second) return true;
  if (!cop_refused++) printf("the NPU cannot reach %p (npu_dma: %p .. %p)\n", p, &dma_from, &dma_to);
  return false;
}
#else
static bool cop_reaches(const void*) { return true; }
#endif
#ifndef COP_OWN_MAP
extern "C" int cop_map(const void* p, uint32_t* region, uint64_t* offset) { return *region = 0, *offset = reinterpret_cast<uint64_t>(p), cop_off || !cop_reaches(p) ? -1 : 0; }
#endif
// Something goes wrong with one of the next lists: the driver and the kernels have to notice.
static struct { int64_t in = -1; int kind = 0; uint32_t after = 0; uint64_t hits = 0; } cop_fault;      // in: lists until then, -1: never
enum { FAULT_DRAM, FAULT_TIMEOUT, FAULT_DEAD, FAULTS };       // an error response after so many words; aborted after so many cycles; nothing is computed
extern "C" void cop_trace(uint32_t word, int op, int what) { cop->marks.push_back({word, op, what}); }
static struct { uint32_t reg = ~0u, value = 0; } cop_wrong;                                 // this register says something else: another NPU, or none
extern "C" uint32_t cop_read(uint32_t reg) { return reg == cop_wrong.reg ? cop_wrong.value : cop->rd(reg); }
// COP_RECORD=file: every list, as {words, words ..}; a mark (0) ends a frame or a hop. two_npus.cc plays them again.
static FILE* cop_record = getenv("COP_RECORD") ? fopen(getenv("COP_RECORD"), "wb") : nullptr;
static void cop_record_mark() { const uint64_t n = 0; if (cop_record) fwrite(&n, 8, 1, cop_record), fflush(cop_record); }
extern "C" int cop_run(const uint64_t* list, uint32_t words, uint32_t* cycles) {
  cop_words += words;
  if (cop_record && !cop_null) { const uint64_t n = words; fwrite(&n, 8, 1, cop_record), fwrite(list, 8, words, cop_record); }
  if (cop_null) return *cycles = 0, 0;
  cop_check.run(list, words);
  const bool fault = cop_fault.in >= 0 && cop_fault.in-- == 0;
  if (!cop_reaches(list)) return -1;
  if (fault && cop_fault.kind == FAULT_DEAD) return cop_fault.hits++, *cycles = 0, -1;
  if (fault && cop_fault.kind == FAULT_DRAM) cop->fail_at = cop->beats_r + cop->beats_w + cop_fault.after;
  const uint64_t before = cop->failures;
  cop->start(list, words);
  if (fault && cop_fault.kind == FAULT_TIMEOUT) {
    for (uint32_t i = 0; i < cop_fault.after && !cop->t.irq_o; i++) cop->tick();
    if (!cop->t.irq_o) cop->wr(COP_STATUS, 1);
  }
  const int e = cop->finish();
  cop->fail_at = ~0ull;
  if (e == COP_E_ABORT ? fault && cop_fault.kind == FAULT_TIMEOUT : cop->failures > before) cop_fault.hits++;
  else if (e) printf("coprocessor error %d after %u words\n", e, cop->rd(COP_COUNT)), exit(2);
  if (!e && cop->failures > before) printf("a DRAM error was not reported\n"), exit(2);
  return *cycles = cop->rd(cop_core ? COP_CORE_CYCLES : COP_CYCLES), e;
}
#endif
