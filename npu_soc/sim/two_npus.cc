// SPDX-License-Identifier: Apache-2.0
// Two coprocessors of different sizes on one DRAM: how much later does the small one finish its hop when the big one computes all the time, and the
// other way round? Both play lists that were recorded from real applications (COP_RECORD, cop_model.h). The time a list takes depends on its commands and
// on the memory, never on the data: reads get zeros, writes are dropped.
//   two_npus big.rec|hog|- first_frame small.rec|- period_cycles hops bytes_per_cycle overhead latency fifo|turns|small
//     hog: the worst neighbour, a list with nothing but transfers, 64 KB in and 64 KB out, again and again
//     bytes_per_cycle, overhead: what the DRAM can move, and the cycles it loses with every burst     latency: cycles from the choice of a burst to its first word
//     fifo: bursts in the order of arrival    turns: the two NPUs take turns    small: the small one always goes first
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>
#include "Vbig.h"
#include "Vsmall.h"
#include "npu_cop.h"
#include "verilated.h"
double sc_time_stamp() { return 0; }
typedef std::vector<uint64_t> List;
typedef std::vector<List> Frame;                   // the lists of a frame or hop, one after another
static std::vector<Frame> load(const char* name) {
  std::vector<Frame> all(1);
  FILE* f = fopen(name, "rb");
  if (!f) perror(name), exit(2);
  for (uint64_t n; fread(&n, 8, 1, f) == 1;) {
    if (!n) { all.emplace_back(); continue; }
    all.back().emplace_back(n);
    if (fread(all.back().back().data(), 8, n, f) != n) exit(2);
  }
  fclose(f);
  if (all.back().empty()) all.pop_back();
  return all;
}
static std::vector<Frame> hog() {
  List l;
  for (uint64_t i = 0; i < 800; i++) {
    const uint64_t store = i & 1, block = uint64_t(1) << 48 | uint64_t(0x10000) << 24;          // one piece of 64 KB: COP_LOAD to 0, COP_STORE from 128 KB
    l.insert(l.end(), {(store ? 3ull : 2ull) << 56 | (0x10000000 + (store << 24) + (i / 2 % 64) * 0x20000), block | store << 17, 0});
  }
  l.push_back(6ull << 56);                         // COP_END
  return {{l}};
}
static uint64_t now;
struct Dram {
  struct Burst { uint64_t arrived; int port, id, bytes; };                                     // id: of the port's own table
  std::deque<Burst> wait[2];
  double per_cycle = 32, overhead = 0, free = 0, busy = 0;
  int latency = 40, last = 0;
  enum { FIFO, TURNS, SMALL } order = FIFO;
  template <class Done> void tick(Done done) {     // one burst after another on the data bus of the memory
    while (free <= double(now) && (!wait[0].empty() || !wait[1].empty())) {
      int p = wait[0].empty() ? 1 : wait[1].empty() ? 0 : order == SMALL ? 1 : order == TURNS ? !last : wait[1].front().arrived < wait[0].front().arrived;
      const Burst b = wait[p].front();
      wait[p].pop_front(), last = p;
      const double takes = overhead + b.bytes / per_cycle;
      free = std::max(free, double(now)) + takes, busy += takes;
      done(b, now + uint64_t(latency), takes);
    }
  }
} dram;
static const uint64_t LIST = uint64_t(1) << 47;    // where the lists are; everything else is data nobody looks at
template <class T> struct Npu {
  T t;
  enum { BUS = sizeof(T::m_axi_rdata) };
  struct Read { uint64_t a; int id, n; double at, step; bool served; };                       // at: its next word
  struct Write { int left, bytes; };
  int port;
  std::deque<Read> rq;
  std::deque<Write> wq;
  std::deque<uint64_t> bq;                         // when the memory answers
  const List* list = nullptr;
  uint64_t bytes = 0;
  explicit Npu(int p) : port(p) {
    t.aclk = 0, t.aresetn = 0, t.s_axi_bready = 1, t.s_axi_rready = 1, t.s_axi_awvalid = t.s_axi_wvalid = t.s_axi_arvalid = 0, t.s_axi_wstrb = 15;
    t.m_axi_bid = 0, t.m_axi_bresp = 0, t.m_axi_rresp = 0;
  }
  void low() {                                     // what the memory drives in this cycle
    t.m_axi_arready = t.m_axi_awready = 1, t.m_axi_wready = !wq.empty();
    const bool r = !rq.empty() && rq.front().served && rq.front().at <= double(now);
    t.m_axi_rvalid = r, memset(&t.m_axi_rdata, 0, BUS);
    if (r) {
      const Read& q = rq.front();
      t.m_axi_rid = q.id, t.m_axi_rlast = q.n == 1;
      if (q.a >= LIST) for (int i = 0; i < BUS / 8; i++) { const uint64_t k = (q.a - LIST) / 8 + i; const uint64_t w = k < list->size() ? (*list)[k] : 0; memcpy(reinterpret_cast<char*>(&t.m_axi_rdata) + 8 * i, &w, 8); }
    }
    t.m_axi_bvalid = !bq.empty() && bq.front() <= now;
    t.aclk = 0, t.eval();
    if (r) { Read& q = rq.front(); q.a += BUS, q.at = std::max(q.at + q.step, double(now + 1)), bytes += BUS; if (!--q.n) rq.pop_front(); }
    if (t.m_axi_bvalid) bq.pop_front();
    if (t.m_axi_wvalid && t.m_axi_wready && (bytes += BUS, !--wq.front().left)) dram.wait[port].push_back({now, port, -1, wq.front().bytes}), wq.pop_front();
    if (t.m_axi_arvalid) rq.push_back({t.m_axi_araddr, t.m_axi_arid, t.m_axi_arlen + 1, 0, 1, false}), dram.wait[port].push_back({now, port, t.m_axi_arid, (t.m_axi_arlen + 1) * BUS});
    if (t.m_axi_awvalid) wq.push_back({t.m_axi_awlen + 1, (t.m_axi_awlen + 1) * BUS});
  }
  void high() { t.aclk = 1, t.eval(); }
  void served(const Dram::Burst& b, uint64_t at, double takes) {
    if (b.id < 0) { bq.push_back(at + uint64_t(takes)); return; }
    for (Read& q : rq) if (!q.served) { q.served = true, q.at = double(at), q.step = std::max(1.0, takes / q.n); break; }      // reads of one port are served in order
  }
};
static Npu<Vbig>* big;
static Npu<Vsmall>* small_;
static void tick() {
  big->low(), small_->low();
  dram.tick([](const Dram::Burst& b, uint64_t at, double takes) { if (b.port) small_->served(b, at, takes); else big->served(b, at, takes); });
  big->high(), small_->high(), now++;
}
template <class T> static void wr(Npu<T>* n, uint32_t a, uint32_t v) {
  n->t.s_axi_awaddr = a, n->t.s_axi_wdata = v, n->t.s_axi_awvalid = n->t.s_axi_wvalid = 1;
  tick(), n->t.s_axi_awvalid = n->t.s_axi_wvalid = 0, tick(), tick();
}
template <class T> static uint32_t rd(Npu<T>* n, uint32_t a) {
  n->t.s_axi_araddr = a, n->t.s_axi_arvalid = 1, tick(), n->t.s_axi_arvalid = 0;
  n->t.aclk = 0, n->t.eval();
  if (!n->t.s_axi_rvalid) printf("register read\n"), exit(2);
  const uint32_t v = n->t.s_axi_rdata;
  return tick(), v;
}
template <class T> struct Player {                 // plays frames; one after another
  Npu<T>* n;
  const std::vector<Frame>* all;
  size_t frame = 0, list = 0;
  bool running = false;
  uint64_t cycles = 0, frame_cycles = 0;           // counted by the NPU
  void start(size_t f) { frame = f, list = 0, running = true, frame_cycles = 0, go(); }
  void go() {
    const List& l = (*all)[frame][list];
    n->list = &l, wr(n, COP_LIST_LO, uint32_t(LIST)), wr(n, COP_LIST_HI, uint32_t(LIST >> 32)), wr(n, COP_DOORBELL, uint32_t(l.size()));
  }
  bool poll() {                                    // true: the frame has just ended
    if (!running || !n->t.irq_o) return false;
    const uint32_t s = rd(n, COP_STATUS);
    if (s >> 8 & 15) printf("error %x after %u words\n", s, rd(n, COP_COUNT)), exit(2);
    const uint32_t c = rd(n, COP_CYCLES);
    cycles += c, frame_cycles += c, wr(n, COP_IRQ_STATUS, 7);
    if (++list < (*all)[frame].size()) return go(), false;
    return running = false, true;
  }
};
int main(int argc, char** argv) {
  if (argc < 10) return 2;
  const bool has_big = strcmp(argv[1], "-") != 0, has_small = strcmp(argv[3], "-") != 0;
  std::vector<Frame> b = !has_big ? std::vector<Frame>() : strcmp(argv[1], "hog") ? load(argv[1]) : hog(), s = has_small ? load(argv[3]) : std::vector<Frame>();
  if (has_big && b.size() == 1) {                  // a recording without marks: the lists from this one on are the frame
    b[0].erase(b[0].begin(), b[0].begin() + std::min<long>(atol(argv[2]), long(b[0].size()) - 1));
  }
  const uint64_t period = strtoull(argv[4], nullptr, 0);
  size_t hops = size_t(atol(argv[5]));
  dram.per_cycle = atof(argv[6]), dram.overhead = atof(argv[7]), dram.latency = atoi(argv[8]);
  dram.order = argv[9][0] == 't' ? Dram::TURNS : argv[9][0] == 's' ? Dram::SMALL : Dram::FIFO;
  big = new Npu<Vbig>(0), small_ = new Npu<Vsmall>(1);
  for (int i = 0; i < 5; i++) tick();
  big->t.aresetn = small_->t.aresetn = 1, tick(), tick();
  const auto open = [](auto* n) { wr(n, COP_REGION, 0), wr(n, COP_REGION + 4, 0), wr(n, COP_REGION + 8, ~0u), wr(n, COP_REGION + 12, 0xffff), wr(n, COP_IRQ_ENABLE, COP_IRQ_DONE | COP_IRQ_ERROR); };
  open(big), open(small_);
  Player<Vbig> pb{big, &b};
  Player<Vsmall> ps{small_, &s};
  std::vector<uint64_t> took, frames;
  uint64_t t0 = now, next = now, began = now, missed = 0;
  const size_t want = has_small ? 0 : 1, warm = s.size() > hops ? s.size() - hops : 0;         // the last hops recorded: the first one also loads constants
  if (has_small) for (size_t k = 0; k < std::min<size_t>(warm, 1); k++) { ps.start(k); while (!ps.poll()) tick(); }
  next = t0 = now, began = now, dram.busy = 0, big->bytes = small_->bytes = 0;
  const uint64_t start = now;
  if (has_big) pb.start(0);
  while (has_small ? took.size() < hops : frames.size() < want) {
    if (has_small && !ps.running && now >= next) t0 = next, ps.start(warm + took.size());
    if (ps.poll()) { took.push_back(now - t0), next += period; if (now > next) missed++, next = now; }
    if (pb.poll()) frames.push_back(now - began), began = now, pb.start(0);
    tick();
    if (now - start > 400000000ull) return printf("no end\n"), 1;
  }
  printf("%5.0f bytes per cycle, %.0f lost per burst, latency %3d, %-5s:", dram.per_cycle, dram.overhead, dram.latency, argv[9]);
  if (has_small) {
    std::sort(took.begin(), took.end());
    uint64_t sum = 0;
    for (const uint64_t x : took) sum += x;
    printf(" small: %zu hops, %llu .. %llu cycles, mean %.0f, 90%% below %llu, %llu late;", took.size(), (unsigned long long)took.front(), (unsigned long long)took.back(), double(sum) / double(took.size()),
           (unsigned long long)took[took.size() * 9 / 10], (unsigned long long)missed);
  }
  if (!frames.empty()) printf(" big: frame %llu cycles;", (unsigned long long)*std::max_element(frames.begin(), frames.end()));
  printf(" memory busy %.0f%%, %.1f + %.1f bytes per cycle\n", 100 * dram.busy / double(now - start), double(big->bytes) / double(now - start), double(small_->bytes) / double(now - start));
  return 0;
}
