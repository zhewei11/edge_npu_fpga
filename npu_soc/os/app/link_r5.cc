// SPDX-License-Identifier: Apache-2.0
// The control loop of the firmware on the Cortex-R5 with the link to Linux (link/link.h). In every period: what has Linux written, the setpoints, one hop of a
// streaming network, and the state for Linux. link_linux.cc is the other side.
//   serve NAME HZ [MS]   until Linux says LINK_CMD_QUIT, or has been silent for so long (to test what happens when Linux stops)
//   echo N               N lines from Linux and back while this processor does nothing else: how long the memory takes (link echo)
// This file is in the tightly coupled memory (freertos/r5.ld).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "app.h"
#include "npu_cop.h"
#include "npu.h"
extern "C" {
#include "bsp.h"
}
#include "link.h"
#include "setpoints.h"

namespace {
const float MOST = 3.2f, FASTEST = 20;                          // of the machine that this test imagines: rad, rad/s
enum { KEEP = 60000 };                                          // so many steps are measured
struct {
  link_r5_t link;
  setpoints_t set;
  link_state_t state;
  Loop net;
  uint8_t* again;                                               // the network's outputs for the recording, from step `settled` on
  uint32_t settled;
  uint32_t period, status, quiet, silent, wrong, errors, steps, sessions, targets, commands;
  uint32_t *late, *took, *part;
  bool quit, restart;
} s;

void execute(const link_command_t& c, link_result_t& r) {
  switch (c.what) {
    case LINK_CMD_PING: break;
    case LINK_CMD_START: setpoints_stop(&s.set, LINK_HOLD); break;                              // the first target makes it RUN
    case LINK_CMD_STOP: setpoints_stop(&s.set, LINK_IDLE); break;
    case LINK_CMD_LIMIT: {
      float v;
      memcpy(&v, &c.arg[0], sizeof v);
      r.error = !setpoints_limit(&s.set, v * float(s.set.period_us) * 1e-6f, FASTEST * float(s.set.period_us) * 1e-6f);
      break;
    }
    case LINK_CMD_QUIT: s.quit = true; break;
    case LINK_CMD_STALL: for (const uint64_t t = os_ns(); os_ns() - t < c.arg[0] * 1000ull;) { } break;
    case LINK_CMD_RESTART: s.restart = true; break;             // in the next step: there is time to read the answer
    default: r.error = 1;
  }
}

int step(void*, uint32_t k, uint32_t late) {
  const uint64_t t0 = os_ns();
  link_target_t target;
  link_command_t command;
  if (s.restart) s.restart = false, link_start(&s.link, reinterpret_cast<void*>(BSP_LINK)), setpoints_stop(&s.set, LINK_IDLE);
  s.state.stamp = bsp_counter();
  // here: read the sensors
  const int got = link_poll(&s.link, &target, &command);
  if (got & LINK_ATTACHED) setpoints_stop(&s.set, LINK_IDLE), s.sessions++;
  if (got & LINK_GONE) setpoints_stop(&s.set, s.set.status == LINK_IDLE ? LINK_IDLE : LINK_HOLD);
  if (got & LINK_TARGET) {
    s.targets++, s.state.target_us = setpoints_age(s.state.stamp, target.stamp);
    if (!setpoints_target(&s.set, &target, s.state.target_us)) s.state.refused++;
  }
  if (got & LINK_COMMAND) {
    link_result_t r = {command.what, 0, {0, 0, 0, 0, uint32_t(s.state.stamp), uint32_t(s.state.stamp >> 32)}};
    s.commands++, execute(command, r), link_answer(&s.link, &command, &r);
  }
  if (got & ~LINK_TARGET) bsp_ring_linux();
  setpoints_step(&s.set);
  // here: setpoints to the motors
  const uint64_t t1 = os_ns();
  const uint32_t h = k % s.net.hops, n = s.net.bytes_out;
  if (loop_hop(s.net, h)) s.errors++, npu_recover();
  else {
    const int8_t* const y = stream_out(&s.net.s, nullptr);
    for (uint32_t i = 0; i < 16 && i < n; i++) s.state.extra[i] = y[i];
    if (k < s.net.hops) s.wrong += !loop_same(s.net, h);        // the recording comes again and again, but the network remembers the end of it: the outputs are
    else if (k - s.settled < s.net.hops) memcpy(s.again + h * n, y, n);         // others than the reference, and always the same when it has forgotten the silence
    else if (k > s.settled) s.wrong += memcmp(s.again + h * n, y, n) != 0;      // before the first one
  }
  const uint64_t t2 = os_ns();
  s.state.status = s.set.status, s.state.late_ns = late;
  memcpy(s.state.value, s.set.now, sizeof s.state.value);
  link_report(&s.link, &s.state);
  if (s.status != s.set.status || s.link.states % LINK_RING_STATES == 0) bsp_ring_linux();
  s.status = s.set.status, s.silent = got ? 0 : s.silent + 1;
  if (s.quiet && s.sessions && s.silent >= s.quiet) s.quit = true;
  const uint64_t t3 = os_ns();
  s.state.took_ns = uint32_t(t3 - t0), s.state.overruns += late + s.state.took_ns > s.period;
  if (k < KEEP) s.late[k] = late, s.took[k] = uint32_t(t3 - t0), s.part[k] = uint32_t(t1 - t0 + t3 - t2);
  return s.steps++, !s.quit;
}

void serve(const char* name, uint32_t hz, uint32_t quiet_ms) {
  if (!loop_open(s.net, name)) return;
  s.period = 1000000000u / hz, s.quiet = uint32_t(uint64_t(quiet_ms) * hz / 1000);
  for (uint32_t i = 0; i < s.net.s.file->tensors; i++) s.settled += s.net.s.tensor[i].history / s.net.s.tensor[i].rows + 1;
  s.settled = (s.settled / s.net.hops + 1) * s.net.hops;
  s.again = static_cast<uint8_t*>(malloc(s.net.hops * s.net.bytes_out));
  s.late = static_cast<uint32_t*>(malloc(3 * 4 * KEEP)), s.took = s.late + KEEP, s.part = s.took + KEEP;
  if (!s.again || !s.late) return failures++, out("serve: no memory\n");
  setpoints_init(&s.set, s.period / 1000, -MOST, MOST, FASTEST / float(hz));
  link_start(&s.link, reinterpret_cast<void*>(BSP_LINK)), bsp_ring_linux();
  out("serve: the link is open\n");
  os_periodic(s.period, step, nullptr);
  if (s.wrong || s.errors) failures++;
  const char* const status[] = {"IDLE", "RUN", "HOLD"};
  out("serve %s at %u Hz: %s, %u steps, %u later than their period; %u sessions, %u targets, %u refused, %u rejected, %u commands; at the end: %s, no message for %u steps\n", name, unsigned(hz),
      s.wrong || s.errors ? "WRONG" : "bit-exact", unsigned(s.steps), unsigned(s.state.overruns), unsigned(s.sessions), unsigned(s.targets), unsigned(s.state.refused), unsigned(s.link.rejected),
      unsigned(s.commands), status[s.set.status], unsigned(s.silent));
  const uint32_t n = s.steps < KEEP ? s.steps : uint32_t(KEEP);
  spread("  link and setpoints", s.part, n), spread("  step, start to end", s.took, n), spread("  wake-up after the timer", s.late, n);
}

void echo(uint32_t n) {
  volatile uint32_t* const in = reinterpret_cast<uint32_t*>(BSP_LINK + LINK_BYTES - 4096);     // the last pages of both halves: a counter, and a line
  uint32_t* const back = reinterpret_cast<uint32_t*>(BSP_LINK + LINK_HALF - 4096);
  uint32_t line[8];
  LINK_STORE(back, 0);
  for (uint32_t i = 1; i <= n; i++) {
    while (LINK_LOAD(in) != i) { }
    LINK_BARRIER(0);
    LINK_READ(line, const_cast<uint32_t*>(in) + 16), LINK_WRITE(back + 16, line);
    LINK_BARRIER(0);
    LINK_STORE(back, i);
  }
  out("echo: %u lines\n", unsigned(n));
}
}  // namespace

bool link_command(const char* line) {
  char name[60];
  unsigned a, b = 0;
  if (sscanf(line, "serve %59s %u %u", name, &a, &b) >= 2) return serve(name, a, b), true;
  if (sscanf(line, "echo %u", &a) == 1) return echo(a), true;
  return false;
}
