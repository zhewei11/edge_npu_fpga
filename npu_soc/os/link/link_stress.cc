// SPDX-License-Identifier: Apache-2.0
// link.h as it is, between real threads at full speed (link_test.cc: every order, on a simulated memory). One thread is the firmware, one is a program that is
// "killed" and started again all the time, one only reads the states.   link_stress [seconds]. Runs on Arm computers only, like the link itself
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#ifdef NO_BARRIER                                               // to see whether this test finds anything
#define LINK_BARRIER(n) do { if ((n) == NO_BARRIER) __asm volatile("" ::: "memory"); else __asm volatile("dmb sy" ::: "memory"); } while (0)
#endif
#include "link.h"
alignas(4096) static uint32_t memory[LINK_BYTES / 4];
static std::atomic<bool> stop;
static std::atomic<int> failures;
#define CHECK(x, ...) ((x) || failures++ >= 5 ? 0 : (printf("  line %d: %s: ", __LINE__, #x), printf(__VA_ARGS__), printf("\n")))
static float pattern(uint32_t a, uint32_t b, int i) { return float((a * 77 + b * 5 + uint32_t(i)) & 0xffffff); }
static uint64_t targets, commands, sessions, states, seen, lost, restarts;

static void firmware() {
  link_r5_t l;
  std::mt19937 rng(1);
  uint32_t who = 0, last_target = 0, last_command = 0, start = 0;
  for (link_start(&l, memory); !stop; ) {
    link_target_t t;
    link_command_t c;
    const int got = link_poll(&l, &t, &c);
    if (got & LINK_ATTACHED) who = last_target = last_command = 0, sessions++;
    if (got & LINK_TARGET) {
      for (int i = 0; i < LINK_VALUES; i++) CHECK(t.value[i] == pattern(t.mode, t.reach_us, i), "torn target");
      CHECK((!who || who == t.mode) && t.reach_us > last_target, "target %u of program %u after %u of %u", t.reach_us, t.mode, last_target, who);
      who = t.mode, last_target = t.reach_us, targets++;
    }
    if (got & LINK_COMMAND) {
      CHECK((!who || who == c.arg[0]) && c.arg[1] == last_command + 1, "command %u of program %u after %u of %u", c.arg[1], c.arg[0], last_command, who);
      const link_result_t r = {c.what, 0, {c.arg[0], c.arg[1], c.arg[0] ^ c.arg[1]}};
      who = c.arg[0], last_command = c.arg[1], commands++, link_answer(&l, &c, &r);
    }
    link_state_t s = {};
    s.stamp = l.states, s.extra[0] = float(start);
    for (int i = 0; i < LINK_VALUES; i++) s.value[i] = pattern(l.states, start, i);
    link_report(&l, &s), states++;
    CHECK(!l.rejected, "%u rejected", l.rejected);
    if (rng() % 200000 == 0) start++, restarts++, link_start(&l, memory), who = 0;
    for (uint32_t i = rng() % 64; i--; ) __asm volatile("yield");
  }
}
static void open(link_t* l) { *l = {}, l->in = (const link_rpu*)memory, l->out = (link_apu*)(memory + LINK_HALF / 4); }
static bool check(const link_state_t& s) {
  bool ok = s.stamp == s.step;
  for (int i = 0; i < LINK_VALUES; i++) ok &= s.value[i] == pattern(s.step, uint32_t(s.extra[0]), i);
  return CHECK(ok, "torn state %u", s.step), ok;
}
static uint32_t most;                                           // commands without an answer at the same time
static void program() {
  std::mt19937 rng(2);
  for (uint32_t id = 1; !stop; id++) {
    link_t l;
    link_state_t s;
    uint32_t sent = 0, asked = 0, read = 0;
    __asm volatile("dmb sy");
    LINK_STORE(memory + LINK_HALF / 4, 0);                      // what the kernel driver does
    __asm volatile("dmb sy");
    open(&l);
    for (bool attached = false; !attached && !stop; ) {
      if (link_hello(&l)) continue;
      for (int i = 0; i < 100000 && !attached; i++) attached = link_same(&l);
    }
    for (uint32_t n = rng() % 2000; n-- && !stop; ) {           // then it is killed
      if (rng() % 2) {
        link_target_t t = {};
        t.mode = id, t.reach_us = ++sent;
        for (int i = 0; i < LINK_VALUES; i++) t.value[i] = pattern(id, sent, i);
        if (!link_send(&l, &t)) break;
      } else {
        link_result_t r;
        int e = 0;
        for (uint32_t burst = rng() % 8 ? 1 : 40; burst-- && !e && asked - read < LINK_COMMANDS - 1; ) {                        // one, or as many as there is place for
          link_command_t c = {0, LINK_CMD_PING, {id, asked + 1}};
          uint32_t number;
          if (!(e = link_ask(&l, &c, &number))) CHECK(number == asked, "command %u has number %u", asked, number), asked++;
        }
        if (e && e != LINK_NOT_YET) break;
        if (asked - read > most) most = asked - read;
        if (rng() % 64 == 0) break;                             // without waiting for the answers
        for (e = 0; read < asked && !stop && !e; ) {
          if ((e = link_result(&l, read, &r)) == LINK_NOT_YET) { e = 0; continue; }
          if (e) break;
          read++, CHECK(r.arg[0] == id && r.arg[1] == read && r.arg[2] == (id ^ read), "command %u of program %u got the answer to %u of %u", read, id, r.arg[1], r.arg[0]);
        }
        if (e) break;
      }
      if (link_newest(&l, &s) == LINK_OK) check(s), CHECK(s.session != l.session || s.target <= sent, "target %u reported, %u sent", s.target, sent);
    }
  }
}
static void reader() {
  link_t l;
  link_state_t s;
  uint32_t last = 0;
  bool first = true;                                            // looked while the firmware started: the next one may be number 0
  for (open(&l); !stop; ) {
    const int e = link_next(&l, &s);
    if (e == LINK_RESTARTED || !l.generation) { lost += l.lost; while (link_look(&l) && !stop) {} first = true; continue; }
    if (e) continue;
    check(s), CHECK(s.step + 1 == l.next && (first || s.step > last), "state %u after %u", s.step, last), last = s.step, first = false, seen++;
  }
  lost += l.lost;
}
int main(int argc, char** argv) {
  std::thread t[] = {std::thread(firmware), std::thread(program), std::thread(reader)};
  std::this_thread::sleep_for(std::chrono::seconds(argc > 1 ? atoi(argv[1]) : 5)), stop = true;
  for (auto& x : t) x.join();
  printf("stress: %llu sessions, %llu restarts of the firmware, %llu targets, %llu commands, %llu states, %llu of them read by another thread, %llu too late: %d failures\n", (unsigned long long)sessions,
         (unsigned long long)restarts, (unsigned long long)targets, (unsigned long long)commands, (unsigned long long)states, (unsigned long long)seen, (unsigned long long)lost, failures.load());
  return failures || !commands || !seen || most != LINK_COMMANDS - 1;
}
