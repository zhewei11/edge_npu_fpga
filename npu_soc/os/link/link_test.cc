// SPDX-License-Identifier: Apache-2.0
// Tests link.h on any computer, without the simulated board. The firmware and a program run in turns in one thread, on a simulated shared memory:
//   shapes    is the simulated memory right? Known results for Arm processors
//   rings, sessions, full, killed, restarted
//             tries EVERY order of their memory accesses with up to a given number of switches between the two; the program is killed, or the firmware starts
//             again, at every single access; full: with as many commands at once as there is place for. Here each access is visible at once
//   weak      random orders on a memory as weakly ordered as Arm allows: stores become visible late and in another order, loads return old values, until a
//             barrier forbids it. Programs are killed and the firmware restarts at random. With a third argument this barrier is left out, and a failure must be found
//   garbage   the program's half of the memory is overwritten with random numbers while the firmware runs
//   setpoints setpoints.h with random targets, among them impossible ones
// link_stress.cc does the same with real threads. All of it: test.sh
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include <stdint.h>
#include <ucontext.h>
static uint32_t shared_load(const volatile void* p, bool may_switch = true);
static void shared_store(volatile void* p, uint32_t v, bool may_switch = true);
static void shared_barrier(int which);
static void shared_copy(void* to, const void* from, bool read) {        // tearing inside of a line: possible at every word, tried in the middle
  for (int i = 0; i < 8; i++) {
    if (read) ((uint32_t*)to)[i] = shared_load((const uint32_t*)from + i, i % 4 == 0);
    else shared_store((uint32_t*)to + i, ((const uint32_t*)from)[i], i % 4 == 0);
  }
}
#define LINK_LOAD(p) shared_load(p)
#define LINK_STORE(p, v) shared_store(p, v)
#define LINK_READ(to, from) shared_copy(to, from, true)
#define LINK_WRITE(to, from) shared_copy(to, from, false)
#define LINK_BARRIER(n) shared_barrier(n)
static uint32_t layout[3] = {1, 1, 1};                          // of the firmware, of the programs, and for running == NOBODY
extern int running;
#define LINK_LAYOUT layout[running]
#include "link.h"
#include "setpoints.h"

static int failures;
#define CHECK(x, ...) ((x) || failures++ >= 3 ? 0 : (printf("  line %d: %s ", __LINE__, #x), printf(" " __VA_ARGS__), printf("\n")))
static std::mt19937 rng(1);
static uint32_t below(uint32_t n) { return rng() % n; }
static bool chance(double p) { return rng() < p * 4294967296.0; }

// ================================================================ two sides that take turns, each with its own stack
enum { FIRMWARE, PROGRAM, SIDES, NOBODY = SIDES, NO_VICTIM };
static jmp_buf place[SIDES + 1];
static std::function<void()> body[SIDES];
static bool done[SIDES];
int running = NOBODY;
__attribute__((noinline)) static void resume(int to) { if (!_setjmp(place[running])) running = to, _longjmp(place[to], 1); }
static void side() { for (resume(NOBODY);; ) body[running](), done[running] = true, resume(done[1 - running] ? int(NOBODY) : 1 - running); }
static void create() {
  for (int i = 0; i < SIDES; i++) {
    static ucontext_t c[SIDES], back;
    static char stack[SIDES][1 << 18];
    getcontext(&c[i]), c[i].uc_stack.ss_sp = stack[i], c[i].uc_stack.ss_size = sizeof stack[i], c[i].uc_link = &back;
    makecontext(&c[i], side, 0);
    if (!_setjmp(place[NOBODY])) running = i, setcontext(&c[i]);
  }
}
struct Killed {};
static std::vector<uint32_t> cut;                               // switch to the other side before these accesses (all tests except `weak`)
static uint32_t accesses, next_cut, waits;                      // in this run
static int victim = NO_VICTIM;                                  // this side ends before its access number `kill_at` (then NO_VICTIM again)
static uint32_t kill_at, patience = 300;                        // patience: so often a side waits for the other one in a run
static bool immortal;                                           // the kernel, and the last program
static double p_switch, p_commit, p_stale;

// ================================================================ the memory
static uint32_t memory[LINK_BYTES / 4];                         // what everybody sees who does not look at old values
struct Past { uint32_t value, time; };                          // time: the position in the order of all stores
struct Pending { uint32_t word, value; };
static std::vector<Past> past[LINK_BYTES / 4];                  // values of this word, the oldest one first (only `weak`)
static uint32_t least[SIDES][LINK_BYTES / 4];                   // this side has seen past[word][least] or a newer one
static std::vector<std::pair<uint32_t, uint32_t>> before;       // words that this run has changed, and their old values
static struct { std::vector<Pending> pending; uint32_t seen, floor; } cpu[SIDES];                // seen: the latest time it has seen; floor: that at the last barrier
static bool weak;
static uint32_t now;
static int left_out;                                            // this barrier does nothing
static uint32_t word_of(const volatile void* p) { return uint32_t((const volatile uint32_t*)p - memory); }

static void commit(int s, bool all) {                           // one of the pending stores becomes visible, not necessarily the oldest one
  auto& q = cpu[s].pending;
  while (!q.empty()) {
    size_t i = below(uint32_t(q.size()));
    for (size_t k = 0; k < i; k++) if (q[k].word == q[i].word) i = k;                            // stores to the same word stay in order
    const Pending x = q[i];
    q.erase(q.begin() + long(i));
    auto& h = past[x.word];
    if (h.empty()) before.push_back({x.word, memory[x.word]}), h.push_back({memory[x.word], 0});
    h.push_back({x.value, ++now}), memory[x.word] = x.value, least[s][x.word] = uint32_t(h.size() - 1), cpu[s].seen = now;
    if (!all) break;
  }
}
static void point() {                                           // before each access
  const uint32_t a = accesses++;
  if (running == victim && !(running == PROGRAM && immortal) && kill_at-- == 0) { victim = NO_VICTIM; throw Killed(); }
  if (weak ? chance(p_switch) : next_cut < cut.size() && cut[next_cut] == a) { next_cut++; if (!done[1 - running]) resume(1 - running); }
  if (weak) for (int s = 0; s < SIDES; s++) while (!cpu[s].pending.empty() && chance(p_commit)) commit(s, false);
}
static uint32_t shared_load(const volatile void* p, bool may_switch) {
  if (weak || may_switch) point();
  const uint32_t w = word_of(p);
  if (!weak) return memory[w];
  auto& c = cpu[running];
  for (size_t i = c.pending.size(); i--; ) if (c.pending[i].word == w) return c.pending[i].value;
  const auto& h = past[w];
  if (h.empty()) return memory[w];
  uint32_t i = uint32_t(h.size() - 1);
  if (chance(p_stale)) {
    uint32_t oldest = least[running][w];
    while (oldest < i && h[oldest + 1].time <= c.floor) oldest++;
    i = oldest + below(i - oldest + 1);
  }
  least[running][w] = i, c.seen = std::max(c.seen, h[i].time);
  return h[i].value;
}
static void shared_store(volatile void* p, uint32_t v, bool may_switch) {
  if (weak || may_switch) point();
  const uint32_t w = word_of(p);
  if (weak) cpu[running].pending.push_back({w, v});
  else before.push_back({w, memory[w]}), memory[w] = v;
}
static void shared_barrier(int which) {                         // dmb sy: what this side has stored becomes visible before, and loads after it are not older than what it has seen
  if (weak && which != left_out) commit(running, true), cpu[running].floor = cpu[running].seen;
}
static void run(std::function<void()> firmware, std::function<void()> program) {
  accesses = next_cut = waits = now = 0, body[FIRMWARE] = firmware, body[PROGRAM] = program, done[0] = done[1] = false;
  resume(FIRMWARE);
  while (!cpu[0].pending.empty() || !cpu[1].pending.empty()) commit(int(below(SIDES)), false);
  for (auto& c : cpu) c.seen = c.floor = 0;
}
static void reset(bool restore = true) {                        // the memory as before the run; or the next one begins with what this one has left behind
  for (; !before.empty(); before.pop_back()) {
    const uint32_t w = before.back().first;
    if (restore) memory[w] = before.back().second;
    past[w].clear(), least[0][w] = least[1][w] = 0;
  }
}
static bool wait() { if (++waits > patience) return false; if (!done[1 - running]) resume(1 - running); return true; }         // false: this takes too long

static uint64_t runs;
static void every_order(uint32_t switches, int who, uint32_t when, const std::function<void()>& firmware, const std::function<void()>& program, uint32_t from = 0) {
  victim = who, kill_at = when, run(firmware, program), reset(), runs++;
  const uint32_t n = accesses;
  if (switches) for (uint32_t i = from; i < n && !failures; i++) cut.push_back(i), every_order(switches - 1, who, when, firmware, program, i + 1), cut.pop_back();
}

// ================================================================ tests
static void shapes() {
  uint32_t *const x = memory, *const y = memory + 100, a = 0, b = 0;
  struct { const char* name; std::function<void()> first[2], second[2]; std::function<bool()> odd; bool with_both; } const test[] = {
    {"MP", {[&] { shared_store(x, 1); }, [&] { shared_store(y, 1); }}, {[&] { a = shared_load(y); }, [&] { b = shared_load(x); }}, [&] { return a == 1 && b == 0; }, false},
    {"SB", {[&] { shared_store(x, 1); }, [&] { a = shared_load(y); }}, {[&] { shared_store(y, 1); }, [&] { b = shared_load(x); }}, [&] { return a == 0 && b == 0; }, false},
    {"2+2W", {[&] { shared_store(x, 1); }, [&] { shared_store(y, 2); }}, {[&] { shared_store(y, 1); }, [&] { shared_store(x, 2); }}, [&] { return *x == 1 && *y == 1; }, false},
    {"R", {[&] { shared_store(x, 1); }, [&] { shared_store(y, 1); }}, {[&] { shared_store(y, 2); }, [&] { b = shared_load(x); }}, [&] { return *y == 2 && b == 0; }, false},
    {"CoRR", {[&] { shared_store(x, 1); }, [&] { shared_store(x, 2); }}, {[&] { a = shared_load(x); }, [&] { b = shared_load(x); }}, [&] { return a > b; }, false},
    {"CoWR", {[&] { shared_store(x, 1); }, [&] { a = shared_load(x); }}, {[&] { shared_store(x, 2); }, [&] {}}, [&] { return a == 0; }, false},
  };
  weak = true, p_switch = p_commit = p_stale = 0.5, *x = *y = 0;
  for (const auto& t : test) {
    for (int f = 0; f < 4; f++) {
      int seen = 0;
      for (int i = 0; i < 20000; i++) {
        a = b = 0;
        run([&] { t.first[0](); if (f & 1) shared_barrier(99); t.first[1](); }, [&] { t.second[0](); if (f & 2) shared_barrier(99); t.second[1](); });
        seen += t.odd(), reset();
      }
      const bool possible = strncmp(t.name, "Co", 2) && f != 3;
      CHECK(possible == (seen > 0), "%s with barriers %d: seen %d times, on Arm this is %s", t.name, f, seen, possible ? "possible" : "impossible");
    }
  }
  printf("shapes: %zu patterns, each with 0 to 2 barriers\n", sizeof test / sizeof *test);
}

static uint32_t mix(uint32_t n, uint32_t i) { n = (n + 1) * 0x9e3779b1u + i; return (n ^ n >> 15) * 0x85ebca6bu; }
struct Item { uint32_t w[8]; };
// A ring alone: a writer that writes much more than it holds, and a reader of the newest item or of all of them. `first`: the numbers go over 2^32.
static void ring(const std::function<void(const std::function<void()>&, const std::function<void()>&)>& test, uint32_t slots, uint32_t first) {
  uint32_t *const count = memory, *const items = memory + 16;
  const auto fill = [](uint32_t n) { Item x; for (uint32_t i = 0; i < 8; i++) x.w[i] = mix(n, i); return x; };
  *count = first;
  for (uint32_t n = first - slots; n != first; n++) { const Item x = fill(n); memcpy(items + n % slots * 8, &x, sizeof x); }
  const auto writer = [=] { for (uint32_t n = first; n != first + slots + 3; n++) { const Item x = fill(n); link_put(count, items, slots, sizeof x, n, &x); } };
  const auto check = [=](const Item& x, uint32_t n) { const Item y = fill(n); CHECK(!memcmp(&x, &y, sizeof x), "item %u is torn or another one", n); };
  test(writer, [=] {
    uint32_t last = first - 1;
    for (int i = 0; i < 4; i++) {
      Item x;
      const uint32_t n = shared_load(count) - 1;
      if (!link_get(count, items, slots, sizeof x, n, &x)) check(x, n), CHECK(int32_t(n - last) >= 0, "older than before"), last = n;
    }
  });
  test(writer, [=] {
    uint32_t n = first;
    for (int i = 0; i < 5; i++) {
      Item x;
      const int e = link_get(count, items, slots, sizeof x, n, &x);
      if (!e) check(x, n++);
      if (e > 0) n = shared_load(count) - 1;
    }
  });
}

// The firmware as npu_soc/os/app/link_r5.cc uses the link, and a program as link_linux.c does. Everything they send says from which program and which one it is.
struct Firmware {
  link_r5_t l;
  uint32_t who, commands, targets;                              // in this session
  bool late;                                                    // answers one step later
  bool other;                                                   // after a restart it is a version with other messages
  uint32_t waiting, starts;
  link_command_t c;
  void answer() { const link_result_t r = {c.what, 0, {c.arg[0], c.arg[1], c.arg[0] ^ c.arg[1]}}; link_answer(&l, &c, &r), waiting = 0; }
  void step() {
    link_target_t t;
    link_command_t x;
    if (waiting && !--waiting) answer();                        // its program may have gone since
    const int got = link_poll(&l, &t, &x);
    if (got & LINK_ATTACHED) who = commands = targets = 0, CHECK(layout[FIRMWARE] == layout[PROGRAM], "a program with other messages");
    if (got & (LINK_TARGET | LINK_COMMAND)) CHECK(l.session, "without a session");
    if (got & LINK_TARGET) {
      CHECK(!who || who == t.mode, "a target of program %u in the session of program %u", t.mode, who);
      CHECK(t.reach_us > targets, "target %u after %u", t.reach_us, targets);
      for (int i = 0; i < LINK_VALUES; i++) CHECK(t.value[i] == float(t.mode * 1000 + t.reach_us * 100 + i), "torn target");
      who = t.mode, targets = t.reach_us;
    }
    if (got & LINK_COMMAND) {
      CHECK(!who || who == x.arg[0], "a command of program %u in the session of program %u", x.arg[0], who);
      CHECK(x.arg[1] == commands, "command %u after %u", x.arg[1], commands);
      who = x.arg[0], commands++, c = x, waiting = late;
      if (!late) answer();
    }
    CHECK(!l.rejected, "rejected");
    link_state_t s = {};
    s.stamp = l.states * 3ull;
    for (int i = 0; i < LINK_VALUES; i++) s.value[i] = float(l.states * 64 + i);
    s.extra[0] = s.extra[15] = float(starts);
    link_report(&l, &s);
  }
  void live(uint32_t steps) {                                   // starts again if it is killed
    for (layout[FIRMWARE] = layout[PROGRAM], starts = 1;; starts++) {
      try {
        link_start(&l, memory), who = commands = targets = waiting = 0;
        for (uint32_t i = 0; i < steps && !done[PROGRAM]; i++) step(), wait();
        return;
      } catch (Killed) {
        auto& q = cpu[FIRMWARE].pending;                        // a reset: what was on its way may arrive or not
        for (size_t i = q.size(); i--; ) if (chance(0.5)) q.erase(q.begin() + long(i));
        if (other) layout[FIRMWARE]++;
      }
    }
  }
};
struct Program {
  link_t l;
  uint32_t id, last;                                            // last: number of the last state in the log
  float starts;                                                 // from the first state of this session
  uint32_t most;                                                // commands without an answer at the same time
  int attach() {                                                // link_attach() in link_linux.c
    l = {}, l.in = (const link_rpu*)memory, l.out = (link_apu*)(memory + LINK_HALF / 4), last = ~0u, starts = 0;
    for (uint32_t others = 0;; ) {
      const int e = link_hello(&l);
      others += e == LINK_OTHER_LAYOUT;                         // it may be from the firmware before this one, which is just starting
      if (others > patience / 20) return CHECK(layout[FIRMWARE] != layout[PROGRAM], "it is the same layout"), e;
      for (int i = 0; i < (e ? 1 : 6); i++) { if (!e && link_same(&l)) return 0; if (!wait()) return LINK_NO_ANSWER; }
    }
  }
  uint32_t target(uint32_t n) {
    link_target_t t = {};
    t.mode = id, t.reach_us = n;
    for (int i = 0; i < LINK_VALUES; i++) t.value[i] = float(id * 1000 + n * 100 + i);
    return link_send(&l, &t);
  }
  int command(uint32_t n) {
    link_command_t c = {0, LINK_CMD_PING, {id, n}};
    link_result_t r;
    uint32_t number = 0;
    int e = link_ask(&l, &c, &number);
    CHECK(e != LINK_NOT_YET, "no place for a command");
    if (!e) while ((e = link_result(&l, number, &r)) == LINK_NOT_YET) if (!wait()) return LINK_NO_ANSWER;
    if (!e) CHECK(number == n && r.arg[0] == id && r.arg[1] == n && r.arg[2] == (id ^ n), "the answer to command %u of program %u is that to %u of %u", n, id, r.arg[1], r.arg[0]);
    return e;
  }
  int fill() {                                                  // commands until there is no place for another one; then all must be answered
    uint32_t n = 0, number;
    for (link_command_t c = {}; !link_ask(&l, &c, &number); ) if (++n > LINK_COMMANDS) break;
    CHECK(n == LINK_COMMANDS - 1, "%u commands at once", n);
    while (LINK_LOAD(&l.in->result.count) != n) if (!wait()) return LINK_NO_ANSWER;
    return 0;
  }
  int many(uint32_t first, uint32_t n) {                        // many commands, always as many at once as possible
    for (uint32_t asked = first, read = first; read < first + n; ) {
      link_command_t c = {0, LINK_CMD_PING, {id, asked}};
      link_result_t r;
      uint32_t number = 0;
      int e = asked < first + n && asked - read < LINK_COMMANDS - 1 ? link_ask(&l, &c, &number) : int(LINK_NOT_YET);
      if (!e) { asked++; continue; }
      if (e != LINK_NOT_YET) return e;
      if (asked - read > most) most = asked - read;
      for (; read < asked && !(e = link_result(&l, read, &r)); read++)
        CHECK(r.arg[0] == id && r.arg[1] == read && r.arg[2] == (id ^ read), "the answer to command %u of program %u is that to %u of %u", read, id, r.arg[1], r.arg[0]);
      if (read < asked && e != LINK_NOT_YET) return e;
      if (read < asked && !wait()) return LINK_NO_ANSWER;
    }
    return 0;
  }
  void check(const link_state_t& s) {
    CHECK(s.stamp == s.step * 3ull && s.extra[0] == s.extra[15], "torn state %u", s.step);
    if (!starts) starts = s.extra[0];
    CHECK(s.extra[0] == starts, "state %u of start %g, the session is from start %g", s.step, s.extra[0], starts);
    for (int i = 0; i < LINK_VALUES; i++) CHECK(s.value[i] == float(s.step * 64 + i), "torn state %u", s.step);
  }
  int taken(uint32_t n) {                                       // until the firmware reports that it has this target
    for (link_state_t s;; ) {
      const int e = link_newest(&l, &s);
      if (e == LINK_RESTARTED || (!e && !link_same(&l))) return LINK_RESTARTED;
      if (!e) check(s);
      if (!e && s.session == l.session && s.target >= n) return CHECK(s.target == n, "target %u reported, %u sent", s.target, n), 0;
      if (!wait()) return LINK_NO_ANSWER;
    }
  }
  int log() {                                                   // all states, in order
    link_state_t s;
    int e;
    while (!(e = link_next(&l, &s))) check(s), CHECK(s.step + 1 == l.next && (last == ~0u || s.step == last + 1), "state %u after %u", s.step, last), last = s.step;
    return CHECK(!l.lost, "%u lost", l.lost), e == LINK_NOT_YET ? 0 : e;
  }
  bool work(uint32_t order) {                                   // everything; from the beginning if the firmware starts again meanwhile. False: it has not got through
    for (;;) {
      int e = attach();
      uint32_t targets = 0, commands = 0;
      for (int i = 0; i < 4 && !e; i++) {
        if (order >> i & 1) e = target(targets + 1) == targets + 1 ? targets++, 0 : LINK_RESTARTED;
        else e = command(commands++);
        if (!e && order >> i & 16) e = log();
      }
      if (!e && order & 256) e = many(commands, 1 + (order >> 9) % 40);
      if (!e && targets) e = taken(targets);
      if (!e) e = log();
      if (e != LINK_RESTARTED) return !e || e == LINK_OTHER_LAYOUT;
    }
  }
};
static Firmware firmware;
static Program program;
static void closed() { immortal = true, shared_barrier(99), shared_store(memory + LINK_HALF / 4, 0), shared_barrier(99); }               // r5_link_drv.c: open and close
static void programs(uint32_t n, uint32_t order) {              // one after the other; all but the last one may be killed
  for (uint32_t i = 1; i <= n; i++) {
    closed(), program.id = i, immortal = i == n;
    bool through = true;
    try { through = program.work(order); } catch (Killed) {}
    CHECK(through, "program %u of %u does not get through", i, n);
  }
  closed(), immortal = false;
}
static void power_on() { for (auto& w : memory) w = rng(); }

// ---------------------------------------------------------------- setpoints.h
static void setpoints(uint32_t steps) {
  setpoints_t s = {};
  link_target_t t = {};
  const float low = -2, high = 3;
  uint32_t taken = 0, refused = 0, arrived = 0, held = 0, since = 0, reach = 0, valid = 0;
  bool slow = false;                                            // the limit is in the way: it arrives later
  setpoints_init(&s, 1000, low, high, 0.01f);
  const uint64_t now = 1ull << 40;
  CHECK(setpoints_age(now, now) == 0 && setpoints_age(now, now + 99999) == 0 && setpoints_age(now, now - 99) == 0 && setpoints_age(now, now - 100) == 1);
  CHECK(setpoints_age(now, now - 0xffffffffu) == 42949672 && setpoints_age(now, now - (1ull << 32)) == UINT32_MAX);
  CHECK(setpoints_age(now, now + 100000) == UINT32_MAX && setpoints_age(now, 0) == UINT32_MAX && setpoints_age(now, ~0ull) == UINT32_MAX && setpoints_age(5, 0) == 0);
  for (uint32_t k = 0; k < steps; k++) {
    if (below(1000) == 0) setpoints_stop(&s, below(2) ? LINK_IDLE : LINK_HOLD);
    if (below(200) == 0) setpoints_stop(&s, LINK_HOLD);
    if (below(500) == 0) {
      const float limits[] = {0.01f, 0.5f, 5.0f, 0.0f, -1.0f, 6.0f, NAN, INFINITY}, x = limits[below(8)], before = s.limit;
      CHECK(setpoints_limit(&s, x, 5.0f) == (x > 0 && x <= 5.0f) && s.limit == (x > 0 && x <= 5.0f ? x : before));
    }
    if (below(30) == 0) {
      bool possible = s.status != LINK_IDLE;
      const setpoints_t before = s;
      for (float& v : t.value) {
        v = low + (high - low) * float(below(1000001)) / 1000000;
        if (below(400) == 0) { const uint32_t any = uint32_t(rng()); memcpy(&v, &any, 4); }
        if (below(2000) == 0) v = below(2) ? NAN : INFINITY;
        if (!(v >= low && v <= high)) possible = false;
      }
      t.reach_us = below(4) ? below(40000) : uint32_t(rng()), t.valid_us = below(4) ? below(100000) : uint32_t(rng());
      const uint32_t age = below(3) ? below(1000) : below(2) ? below(100000) : uint32_t(rng()), most = t.valid_us > SETPOINTS_MAX_VALID_US ? SETPOINTS_MAX_VALID_US : t.valid_us;
      if (age >= most) possible = false;
      const bool taken_now = setpoints_target(&s, &t, age);
      CHECK(taken_now == possible);
      if (!taken_now) CHECK(!memcmp(&s, &before, sizeof s)), refused++;
      else taken++, since = 0, slow = false, reach = t.reach_us / 1000 + !(t.reach_us / 1000), valid = (most - age) / 1000, valid += !valid;
    }
    const setpoints_t before = s;
    setpoints_step(&s);
    bool same = true;
    for (int i = 0; i < LINK_VALUES; i++) {
      const float d = fabsf(s.now[i] - before.now[i]);
      CHECK(s.now[i] >= low && s.now[i] <= high && d <= s.limit + 5e-7f);
      if (d > s.limit * 0.999f) slow = true;
      if (d) same = false;
    }
    if (s.status != LINK_RUN) { CHECK(same); if (before.status == LINK_RUN) CHECK(since == valid), held++; }
    else if (++since == reach && !slow) CHECK(!memcmp(s.now, s.to, sizeof s.now)), arrived++;
  }
  CHECK(taken > steps / 100 && refused > steps / 1000 && arrived > steps / 1000 && held > steps / 1000);
  printf("setpoints: %u steps, %u targets taken, %u refused, %u reached in time, %u became too old\n", steps, taken, refused, arrived, held);
}

int main(int argc, char** argv) {
  const auto is = [&](const char* name) { return argc > 1 && !strcmp(argv[1], name); };
  const uint32_t n = argc > 2 ? uint32_t(atoi(argv[2])) : 1;
  setvbuf(stdout, nullptr, _IOLBF, 0), create(), power_on();
  if (is("shapes")) shapes();
  if (is("rings")) {
    for (uint32_t slots : {2u, 4u}) for (uint32_t first : {0u, 0xfffffffdu})
      ring([&](const std::function<void()>& w, const std::function<void()>& r) { if (first) *memory = first; every_order(n, NO_VICTIM, 0, w, r); }, slots, first);
    printf("rings: all orders with up to %u switches: %llu runs\n", n, (unsigned long long)runs);
  }
  for (const bool late : {false, true}) {
    firmware.late = firmware.other = late;
    const auto live = [] { firmware.live(~0u); };
    if (is("sessions")) runs = 0, every_order(n, NO_VICTIM, 0, live, [] { programs(1, 0xa5); }), printf("sessions: answers %s, all orders with up to %u switches: %llu runs\n",
                                                                                     late ? "one step later" : "at once", n, (unsigned long long)runs);
    if (is("full")) {
      runs = program.most = 0;
      every_order(0, NO_VICTIM, 0, [] { firmware.l.rejected = 0, link_start(&firmware.l, memory); link_target_t t; link_command_t c; for (link_result_t r = {}; !done[PROGRAM]; wait()) if (link_poll(&firmware.l, &t, &c) & LINK_COMMAND) link_answer(&firmware.l, &c, &r); },
                  [] { closed(); CHECK(!program.attach() && !program.fill(), "a full ring: not all commands are answered"); closed(), immortal = false; });
      every_order(n, NO_VICTIM, 0, live, [] { closed(), program.id = 1; CHECK(!program.attach() && !program.many(0, 40), "not all commands are answered"); closed(), immortal = false; });
      CHECK(program.most == LINK_COMMANDS - 1, "never full");
      printf("full: up to %u commands at once, answers %s, all orders with up to %u switches: %llu runs\n", program.most, late ? "one step later" : "at once", n, (unsigned long long)runs);
    }
    for (int side : {PROGRAM, FIRMWARE}) {
      if (!is(side == PROGRAM ? "killed" : "restarted")) continue;
      uint32_t k = 0;
      for (runs = 0; k < 2000 && !failures; k++) {
        every_order(0, side, k, live, [side] { programs(side == PROGRAM ? 2 : 1, 0xa5); });
        if (victim != NO_VICTIM) break;                         // it has ended before
        every_order(n, side, k, live, [side] { programs(side == PROGRAM ? 2 : 1, 0xa5); });
      }
      victim = NO_VICTIM;
      printf("%s before each of its %u accesses, answers %s, all orders with up to %u switches: %llu runs\n", argv[1], k, late ? "one step later" : "at once", n, (unsigned long long)runs);
    }
  }
  if (is("setpoints")) rng.seed(n), setpoints(3000000);
  if (is("weak")) {
    const uint32_t seconds_or_runs = argc > 3 ? uint32_t(atoi(argv[3])) : 1000;
    left_out = argc > 4 ? atoi(argv[4]) : 0, weak = true, patience = 40000, rng.seed(n);
    uint32_t i = 0;
    for (; i < seconds_or_runs && !failures; i++) {
      const double sw[] = {0.01, 0.05, 0.2, 0.5}, co[] = {0.02, 0.1, 0.5}, st[] = {0.05, 0.3, 0.7};
      p_switch = sw[below(4)], p_commit = co[below(3)], p_stale = st[below(3)];
      if (i % 4 == 0) {
        const uint32_t slots = 2u << below(2);
        ring([&](const std::function<void()>& w, const std::function<void()>& r) { run(w, r), reset(); }, slots, below(2) ? 0 : 0xfffffffdu);
      } else {
        const uint32_t count = 1 + below(3);
        firmware.late = below(2), firmware.other = below(4) == 0, victim = below(3), kill_at = below(victim == PROGRAM ? 700 * count : 3000);
        if (victim == NOBODY || (count == 1 && victim == PROGRAM)) victim = NO_VICTIM;
        const uint32_t order = rng();
        run([] { firmware.live(~0u); }, [=] { programs(count, order); });
        victim = NO_VICTIM, reset(false);
        if (below(8) == 0) power_on();
      }
    }
    if (left_out) return printf("weak: without barrier %d: %s after %u runs\n", left_out, failures ? "failure found" : "NO FAILURE FOUND", i), !failures;
    printf("weak: %u random runs, seed %u\n", i, n);
  }
  if (is("garbage")) {
    link_r5_t l;
    uint32_t took = 0;
    link_start(&l, memory), rng.seed(n);
    for (uint32_t i = 0; i < 3000000; i++) {
      link_target_t t;
      link_command_t c;
      link_state_t s = {};
      const uint32_t half = LINK_HALF / 4, k = below(8);        // everywhere, or in the words that matter; sometimes the numbers that the firmware expects
      memory[half + (k < 4 ? below(sizeof(link_apu) / 4) : k < 5 ? 0 : k < 6 ? 16 : offsetof(link_apu, command) / 4)] = below(2) ? rng() : below(2) ? l.ticket : below(20);
      const int got = link_poll(&l, &t, &c);
      took += !!(got & (LINK_TARGET | LINK_COMMAND));
      if (got & LINK_COMMAND) { const link_result_t r = {}; link_answer(&l, &c, &r); }
      if (i % 16 == 0) link_report(&l, &s);
      before.clear();
    }
    CHECK(!took, "%u random targets or commands accepted", took), CHECK(l.rejected > 1000, "only %u rejected: this tests nothing", l.rejected);
    printf("garbage: 3000000 steps, %u rejected, %u accepted\n", l.rejected, took);
  }
  if (failures) printf("%d FAILURES\n", failures);
  return !!failures;
}
