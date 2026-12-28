// SPDX-License-Identifier: Apache-2.0
// Linux's side of the tests and measurements of the link with the firmware on the Cortex-R5 (link/link.h). link_r5.cc is the other side.
//   link echo N             round trip of one line while both processors do nothing else ("echo N" there)
//   link attach             opens the link and asks for a session
//   link ping N             commands and their answers, one at a time
//   link targets N HZ       from a program that computes nothing
//   link vision NAME N HZ   a network for each of N pictures; its output is the target
//   link flood MS           targets and commands as fast as possible
//   link garbage MS         random numbers in all the memory that Linux can write, as from a faulty program
//   link stale              targets that are too old, or whose time stamp is from another clock
//   link stall US           the firmware does nothing for so long
//   link restart            the firmware starts again (only the link)
//   link kill N             N programs are killed while they send
//   link reload             the kernel driver is removed and loaded again
//   link quit               the firmware ends its loop and prints what it has measured
//   link crash              Linux stops: kernel panic
// All states of the firmware are read and checked: none may be missing, the setpoints have to be at the target in time and must not jump.
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "app.h"
#include "link_linux.h"

namespace {
const uint32_t STEP_US = 1000;                                  // of the firmware's loop
link_t l;
uint32_t below(uint32_t n) { static uint32_t x = 12345; x ^= x << 13, x ^= x >> 17, x ^= x << 5; return x % n; }
uint64_t ns(int64_t ticks) { return ticks > 0 ? uint64_t(ticks) * (1000000000 / LINK_HZ) : 0; }
// When picture k comes, ns. "60 per second" is 59.94, as with many cameras: then each of 60 pictures falls on another moment of the firmware's period, otherwise on
// one of three
uint64_t picture(uint32_t k, uint32_t hz) { return uint64_t(k) * 1001000000 / hz; }
void sleep_until(uint64_t at) {                                 // CLOCK_MONOTONIC, ns
  const timespec t = {time_t(at / 1000000000), long(at % 1000000000)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR) { }
}
bool check(bool good, const char* what, int64_t a = 0, int64_t b = 0) {
  static int said;
  if (!good && (failures++, said++ < 20)) out("link: WRONG: %s (%lld, %lld)\n", what, static_cast<long long>(a), static_cast<long long>(b));
  return good;
}
bool ok(int e, const char* what) { return check(!e, what, e, e == LINK_NO_DEVICE ? errno : 0); }

// ---------------------------------------------------------------- every state of the firmware
struct Log {
  link_state_t s, last;                                         // the newest one that was read, and the one before
  uint32_t states, overruns, longest;                           // since begin()
  void begin() { states = overruns = longest = 0, l.next = LINK_LOAD(&l.in->state.count), l.lost = 0; }
  template <class F> void read(F each) {                        // all there are
    int e;
    for (; !(e = link_next(&l, &s)); last = s) {
      check(s.step == l.next - 1, "number of a state", s.step, l.next - 1);
      if (!states++) last = s;
      for (int i = 0; i < LINK_VALUES; i++) check(fabsf(s.value[i] - last.value[i]) <= 0.0201f, "a setpoint jumps, 1e-6", int64_t(1e6f * (s.value[i] - last.value[i])), s.step);
      if (s.took_ns > longest && states > 1) longest = s.took_ns;
      overruns += s.overruns - last.overruns, each();
    }
    check(e == LINK_NOT_YET, "reading states", e), check(!l.lost, "states lost", l.lost), l.lost = 0;
  }
  void read() { read([] {}); }
} states;

// ---------------------------------------------------------------- targets, and what becomes of them
struct Targets {
  enum { MEMORY = 64 };
  link_target_t sent[MEMORY];                                   // number n in slot n % 64
  uint32_t *delay, n, room, taken, since, reached;              // delay: from the time stamp until the firmware has taken it
  bool near;                                                    // it can be reached without breaking the limit
  void begin(uint32_t most) { free(delay), delay = static_cast<uint32_t*>(calloc(most, 4)), room = most, n = reached = since = 0, taken = l.sent, near = false, states.begin(); }
  void send(uint64_t stamp, uint32_t hz, const float* value) {
    link_target_t t = {};
    t.stamp = stamp, t.reach_us = 1000000 / hz, t.valid_us = 3 * t.reach_us;
    memcpy(t.value, value, sizeof t.value);
    const uint32_t number = link_send(&l, &t);
    if (check(number, "the firmware does not take targets")) sent[number % MEMORY] = t;
  }
  void read() {
    states.read([this] {
      const link_state_t &s = states.s, &last = states.last;
      if (s.target != taken) {
        const link_target_t &old = sent[taken % MEMORY], &t = sent[s.target % MEMORY];
        if (near && since >= old.reach_us / STEP_US) reached++, check(!memcmp(last.value, old.value, sizeof old.value), "not at the target in time", s.step, taken);
        taken = s.target, since = 0, near = true;
        for (int i = 0; i < LINK_VALUES; i++) if (fabsf(t.value[i] - last.value[i]) > 0.0199f * float(t.reach_us / STEP_US)) near = false;
        if (n < room) delay[n++] = s.target_us * 1000;
      }
      since++;
    });
  }
  void end(const char* what) {                                  // waits for the last one
    usleep(3000), read();
    check(taken == l.sent, "targets that were not taken", l.sent, taken), check(states.s.status == LINK_RUN, "status", states.s.status);
    out("%s: %u targets, %u reached exactly in time, %u steps, %u of them later than their period, longest step %s us\n", what, unsigned(n), unsigned(reached), unsigned(states.states),
        unsigned(states.overruns), us(states.longest).s);
    spread("  from the time stamp until the firmware takes it", delay, n);
  }
} targets;

// ---------------------------------------------------------------- commands of the script
void attach(const char* before = "") {
  link_result_t r;
  const uint64_t t0 = link_time();
  if (!l.in && !ok(link_open(&l, nullptr), "link_open")) return;
  if (!ok(link_attach(&l, 5000), "link_attach")) return;
  const uint64_t t1 = link_time();
  ok(link_call(&l, LINK_CMD_START, nullptr, &r, 100), "start"), check(!r.error, "start refused");
  out("link: %ssession %u after %s us\n", before, unsigned(l.session), us(ns(int64_t(t1 - t0))).s);
}
void echo(uint32_t n) {
  if (!l.in && !ok(link_open(&l, nullptr), "link_open")) return;
  uint32_t *const there = reinterpret_cast<uint32_t*>(l.out) + (LINK_HALF - 4096) / 4, line[8] = {}, *const took = static_cast<uint32_t*>(calloc(n + 1, 4));
  const uint32_t* const back = reinterpret_cast<const uint32_t*>(l.in) + (LINK_HALF - 4096) / 4;
  for (uint32_t i = 0; i <= n; i++) {                           // the first one waits for the firmware
    const uint64_t t0 = link_time();
    line[i % 8] = i;
    LINK_WRITE(there + 16, line);
    LINK_BARRIER(0);
    LINK_STORE(there, i + 1);
    while (LINK_LOAD(back) != i + 1) { }
    LINK_BARRIER(0);
    uint32_t answer[8];
    LINK_READ(answer, back + 16);
    took[i] = uint32_t(ns(int64_t(link_time() - t0)));
    check(!memcmp(answer, line, sizeof line), "echo", i);
  }
  spread("link: one line there and back, both sides only wait for it", took + 1, n), free(took);
}
void ping(uint32_t n) {
  uint32_t* const t[3] = {static_cast<uint32_t*>(calloc(n, 4)), static_cast<uint32_t*>(calloc(n, 4)), static_cast<uint32_t*>(calloc(n, 4))};
  for (uint32_t i = 0; i < n; i++) {
    link_result_t r = {};
    usleep(500 + below(1000));                                  // at any time within the firmware's period
    const uint64_t t0 = link_time();
    if (!ok(link_call(&l, LINK_CMD_PING, nullptr, &r, 100), "ping")) break;
    const uint64_t t2 = link_time(), t1 = r.arg[4] | uint64_t(r.arg[5]) << 32;
    check(!r.error && t1 + LINK_HZ / 100000 > t0 && t1 < t2, "ping: time", int64_t(t1 - t0), int64_t(t2 - t1));
    t[0][i] = uint32_t(ns(int64_t(t1 - t0))), t[1][i] = uint32_t(ns(int64_t(t2 - t1))), t[2][i] = uint32_t(ns(int64_t(t2 - t0)));
  }
  spread("link: command and answer", t[2], n), spread("  until the step that executes it", t[0], n), spread("  from there until this program has the answer", t[1], n);
  for (uint32_t* p : t) free(p);
}
void run_targets(uint32_t n, uint32_t hz) {
  const uint64_t start = os_ns() + 1000000;
  targets.begin(n);
  for (uint32_t k = 0; k < n; k++) {
    float v[LINK_VALUES];
    for (int i = 0; i < LINK_VALUES; i++) v[i] = 1.5f * sinf(3.14159265f * float(k) / float(hz) + float(i));
    sleep_until(start + picture(k, hz)), targets.send(link_time(), hz, v), targets.read();
  }
  targets.end("link: targets");
}

struct Vision : Frames {
  uint32_t hz, late, *took;
  uint64_t start, stamp;
  void before(uint32_t f) override {
    stamp = link_time();
    if (f < 2) return;                                          // the first two take longer: they write the NPU's command lists
    if (f == 2) usleep(5000), targets.begin(f + 100000), start = os_ns() + 1000000;
    const uint64_t at = start + picture(f - 2, hz);
    late += os_ns() > at, sleep_until(at);
    stamp = link_time() - (os_ns() - at) / (1000000000 / LINK_HZ);      // when the picture was there, not when this program noticed it
  }
  void after(uint32_t f, const uint8_t* y, uint32_t bytes) override {
    float v[LINK_VALUES];
    for (uint32_t i = 0; i < LINK_VALUES; i++) v[i] = 0.15f / 128 * float(int8_t(y[i % bytes]));        // here: from what the network has seen to the setpoints
    targets.send(stamp, hz, v);
    if (f >= 2) took[f - 2] = uint32_t(ns(int64_t(link_time() - stamp))), targets.read();
  }
};
void vision(const char* name, uint32_t n, uint32_t hz) {
  Vision v;
  v.hz = hz, v.late = 0, v.took = static_cast<uint32_t*>(calloc(n, 4));
  run_model(name, n + 2, &v);
  targets.end("link: vision"), check(targets.n == n, "pictures without a target", n, targets.n);
  out("link: %u of %u pictures came before the result of the one before was sent\n", unsigned(v.late), unsigned(n));
  spread("  from the picture until its target is sent", v.took, n), free(v.took);
}

// ---------------------------------------------------------------- what must not disturb the firmware
void flood(uint32_t ms) {
  uint32_t sent = 0, asked = 0, taken = 0, number;
  const auto count = [&] { if (states.s.target != states.last.target) taken++, check(states.s.target_us < 10000, "flood: age of a target", states.s.target_us); };
  states.begin(), usleep(2000), states.read();
  link_target_t t = {};
  t.reach_us = 1000, t.valid_us = 1000000;
  memcpy(t.value, states.s.value, sizeof t.value);
  for (const uint64_t end = link_time() + uint64_t(ms) * (LINK_HZ / 1000); link_time() < end; sent++) {
    link_command_t c = {};
    t.stamp = link_time(), check(link_send(&l, &t), "flood: target");
    const int e = link_ask(&l, &c, &number);
    asked += !e, check(!e || e == LINK_NOT_YET, "flood: command", e);
    if (sent % 256 == 0) states.read(count);
  }
  usleep(30000), states.read(count);
  check(LINK_LOAD(&l.in->result.count) == l.asked, "flood: commands without an answer", l.asked, LINK_LOAD(&l.in->result.count));
  check(!states.overruns && states.s.target == l.sent && asked >= ms / 2, "flood", states.overruns, states.s.target);
  out("link: flood of %u targets (the firmware took %u) and %u commands in %u ms: %u steps later than their period, longest step %s us\n", unsigned(sent), unsigned(taken), unsigned(asked),
      unsigned(ms), unsigned(states.overruns), us(states.longest).s);
}
void garbage(uint32_t ms) {
  volatile uint32_t* const half = reinterpret_cast<uint32_t*>(l.out);
  for (int from = 1; from >= 0; from--) {                       // first without the session number, so that the firmware goes on looking for messages
    uint32_t words = 0;
    states.begin(), usleep(2000), states.read();
    const link_state_t before = states.s;
    for (const uint64_t end = link_time() + uint64_t(ms) * (LINK_HZ / 1000); link_time() < end; words++) {
      half[uint32_t(from) + below(sizeof(link_apu) / 4 - uint32_t(from))] = below(0xfffffffbu);
      if (words % 1024 == 0) states.read();
    }
    usleep(3000), states.read();
    check(!states.overruns && states.s.target == before.target && states.s.refused == before.refused, "garbage", states.overruns, states.s.target);
    check(from ? states.s.rejected - before.rejected >= ms / 2 : !states.s.session, "garbage was not noticed", states.s.rejected - before.rejected, states.s.session);
    out("link: %u random words %s: %u messages rejected, %u steps later than their period, longest step %s us\n", unsigned(words), from ? "in the rings" : "everywhere",
        unsigned(states.s.rejected - before.rejected), unsigned(states.overruns), us(states.longest).s);
  }
  attach();
}
void stale() {                                                  // every target counts for 10 ms after its time stamp
  const int64_t now = int64_t(link_time() / (LINK_HZ / 1000000)), ages[] = {0, 5000, 8000, 10000, 2000000, 100000000, now, -5000};
  link_result_t r;
  for (const int64_t age : ages) {
    link_target_t t = {};
    uint32_t run = 0;
    ok(link_call(&l, LINK_CMD_START, nullptr, &r, 100), "stale: start"), states.begin(), usleep(2000), states.read();
    const link_state_t before = states.s;
    memcpy(t.value, before.value, sizeof t.value), t.value[0] += t.value[0] > 0 ? -0.015f : 0.015f;                // reached in one step
    t.reach_us = 1000, t.valid_us = 10000, t.stamp = link_time() - uint64_t(age * (LINK_HZ / 1000000));
    check(link_send(&l, &t), "stale: target"), usleep(13000), states.read([&] { run += states.s.status == LINK_RUN; });
    const link_state_t& s = states.s;
    const bool old = age < 0 || age >= 10000, known = age >= 0 && age < 42000000;
    check(s.target == l.sent && s.status == LINK_HOLD && s.refused - before.refused == old && !memcmp(s.value, old ? before.value : t.value, sizeof s.value), "stale: refused", age, s.refused);
    check(known ? s.target_us >= age && s.target_us < age + 1500 : s.target_us == UINT32_MAX, "stale: age", age, s.target_us);
    check(run == (old ? 0 : s.target_us > 9000 ? 1 : (10000 - s.target_us) / STEP_US), "stale: valid for so many steps", age, run);
  }
  ok(link_call(&l, LINK_CMD_START, nullptr, &r, 100), "stale: start"), out("link: targets are followed until 10 ms after their time stamp; older ones and stamps from another clock are refused\n");
}
void stall(uint32_t time_us) {
  link_state_t s;
  link_result_t r;
  link_command_t c = {};
  uint32_t number;
  uint64_t oldest = 0;
  c.what = LINK_CMD_STALL, c.arg[0] = time_us, states.begin(), usleep(2000), states.read();
  ok(link_ask(&l, &c, &number), "stall");
  for (const uint64_t end = link_time() + uint64_t(time_us + 30000) * (LINK_HZ / 1000000); link_time() < end; usleep(100)) {
    ok(link_newest(&l, &s), "stall: state");
    const uint64_t age = link_time() - s.stamp;
    if (age > oldest) oldest = age;
  }
  ok(link_result(&l, number, &r), "stall: answer"), states.read();
  check(states.overruns && ns(int64_t(oldest)) >= time_us * 1000ull && states.s.late_ns < 200000, "stall", states.overruns, states.s.late_ns);
  out("link: the firmware does nothing for %u us: its newest state was up to %s us old, %u steps later than their period, then in time again\n", unsigned(time_us), us(ns(int64_t(oldest))).s, unsigned(states.overruns));
}
void restart() {
  link_state_t s;
  link_result_t r;
  link_target_t t = {};
  ok(link_call(&l, LINK_CMD_RESTART, nullptr, &r, 100), "restart"), usleep(3000);
  check(!link_same(&l) && !link_send(&l, &t) && link_newest(&l, &s) == LINK_RESTARTED && link_call(&l, LINK_CMD_PING, nullptr, &r, 10) == LINK_RESTARTED, "a restart was not noticed");
  attach("the firmware has started again: ");
}
[[noreturn]] void victim(uint32_t i) {                          // a child process that sends until it is killed
  link_t c;
  link_result_t r;
  if (link_open(&c, nullptr)) _exit(errno == EBUSY ? 2 : 1);
  if (link_attach(&c, 200) || link_call(&c, LINK_CMD_START, nullptr, &r, 100)) _exit(3);
  if (i % 2 && !fork()) for (;;) pause();                       // a child of this one, which still has the file open afterwards
  link_target_t t = {};
  for (t.reach_us = 16000, t.valid_us = 1000000;; i++) {
    for (float& v : t.value) v = i % 64 < 32 ? 0.2f : -0.2f;
    t.stamp = link_time(), link_send(&c, &t);
  }
}
void end_all(pid_t group) {
  kill(-group, SIGKILL);
  while (waitpid(-group, nullptr, 0) > 0) { }                   // this program is process 1: orphans are its children
}
void kill_programs(uint32_t n) {
  link_t w;                                                     // another program that only looks
  link_state_t s = {};
  uint32_t* const took = static_cast<uint32_t*>(calloc(n, 4));
  pid_t p = 0;
  link_close(&l);
  if (!ok(link_watch(&w, nullptr), "link_watch") || !ok(link_look(&w), "link_look")) return;
  for (uint32_t i = 0; i < n; i++) {
    const pid_t before = p;
    p = fork();
    if (!p) setpgid(0, 0), victim(i);
    setpgid(p, p);
    int e = LINK_NOT_YET, how = 0;
    bool ended = false;
    for (const uint64_t end = link_time() + LINK_HZ / 2; (e || s.status != LINK_RUN || !s.session) && !ended && link_time() < end;) link_wait(&w, 5), e = link_newest(&w, &s), ended = waitpid(p, &how, WNOHANG) == p;
    if (!check(!e && s.status == LINK_RUN && !ended, "kill: the program does not start", e, how)) break;
    if (before) end_all(before);                                // what the last one has left behind
    usleep(below(4000));
    const uint64_t t0 = link_time();
    kill(p, SIGKILL), waitpid(p, nullptr, 0);
    while (!(e = link_newest(&w, &s)) && s.session && link_time() < t0 + LINK_HZ / 10) link_wait(&w, 1);
    check(!e && !s.session && s.status == LINK_HOLD, "kill: the firmware goes on", s.session, s.status);
    took[i] = uint32_t(ns(int64_t(s.stamp - t0)));
    const link_state_t then = s;
    usleep(3000), e = link_newest(&w, &s);
    check(!e && s.step > then.step && !memcmp(s.value, then.value, sizeof s.value), "kill: a setpoint moves", e, s.step - then.step);
  }
  if (p) end_all(p);
  spread("link: from killing a program until the firmware holds its position", took, n);
  free(took), link_close(&w), attach();
}
void reload() {
  link_close(&l);
  check(!syscall(SYS_delete_module, "r5_link_drv", O_NONBLOCK), "delete_module", errno);
  const int m = open("/r5_link_drv.ko", O_RDONLY | O_CLOEXEC);
  check(m >= 0 && !syscall(SYS_finit_module, m, "", 0), "finit_module", errno), close(m);
  attach("the driver was removed and loaded again: ");
}
void quit() {
  link_result_t r;
  ok(link_call(&l, LINK_CMD_QUIT, nullptr, &r, 100), "quit"), link_close(&l);
  usleep(400000);                                               // Linux will turn the board off: the firmware needs time to print
}
void crash() {
  run_targets(30, 60);
  out("link: this program is process 1: its end stops the kernel\n"), _exit(1);
}
}  // namespace

bool link_command(const char* line) {
  char name[60];
  unsigned a, b;
  if (strncmp(line, "link ", 5)) return false;
  line += 5;
  if (!strcmp(line, "attach")) attach();
  else if (sscanf(line, "echo %u", &a) == 1) echo(a);
  else if (l.in == nullptr) check(false, "link attach comes first");
  else if (sscanf(line, "ping %u", &a) == 1) ping(a);
  else if (sscanf(line, "targets %u %u", &a, &b) == 2) run_targets(a, b);
  else if (sscanf(line, "vision %59s %u %u", name, &a, &b) == 3) vision(name, a, b);
  else if (sscanf(line, "flood %u", &a) == 1) flood(a);
  else if (sscanf(line, "garbage %u", &a) == 1) garbage(a);
  else if (!strcmp(line, "stale")) stale();
  else if (sscanf(line, "stall %u", &a) == 1) stall(a);
  else if (sscanf(line, "kill %u", &a) == 1) kill_programs(a);
  else if (!strcmp(line, "restart")) restart();
  else if (!strcmp(line, "reload")) reload();
  else if (!strcmp(line, "quit")) quit();
  else if (!strcmp(line, "crash")) crash();
  else return false;
  return true;
}
