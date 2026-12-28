/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include "link_linux.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int map(link_t *l, const char *device, int write) {
  uint64_t hz;
  __asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
  memset(l, 0, sizeof *l);
  l->fd = open(device ? device : "/dev/r5link", (write ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NONBLOCK);
  if (l->fd < 0) return LINK_NO_DEVICE;
  void *const in = mmap(NULL, LINK_HALF, PROT_READ, MAP_SHARED, l->fd, 0);
  void *const out = write ? mmap(NULL, LINK_HALF, PROT_READ | PROT_WRITE, MAP_SHARED, l->fd, LINK_HALF) : NULL;
  if (in != MAP_FAILED) l->in = in;
  if (out != MAP_FAILED) l->out = out;
  const int known = hz > LINK_HZ - LINK_HZ / 100 && hz < LINK_HZ + LINK_HZ / 100;             /* a real ZCU102 says 99.99 MHz */
  if (!known) errno = EINVAL;                           /* a board with another clock: change LINK_HZ */
  if (l->in && (l->out || !write) && known) return LINK_OK;
  const int why = errno;
  return link_close(l), errno = why, LINK_NO_DEVICE;
}
int link_open(link_t *l, const char *device) { return map(l, device, 1); }
int link_watch(link_t *l, const char *device) { return map(l, device, 0); }
void link_close(link_t *l) {
  if (l->in) munmap((void *)l->in, LINK_HALF);
  if (l->out) munmap(l->out, LINK_HALF);
  if (l->fd >= 0) close(l->fd);
  l->in = NULL, l->out = NULL, l->fd = -1;
}
int link_wait(link_t *l, int timeout_ms) {
  struct pollfd p = {.fd = l->fd, .events = POLLIN};
  uint32_t rung;
  const int n = poll(&p, 1, timeout_ms) > 0 && read(l->fd, &rung, sizeof rung) == sizeof rung;
  LINK_BARRIER(0);                                      /* the next look at the memory is later than the bell */
  return n;
}
static int left_ms(uint64_t end) { const int64_t left = (int64_t)(end - link_time()); return left > 0 ? (int)(left / (LINK_HZ / 1000)) + 1 : 0; }
int link_attach(link_t *l, int timeout_ms) {
  const uint64_t end = link_time() + (uint64_t)timeout_ms * (LINK_HZ / 1000);
  for (;;) {
    const int e = link_hello(l);
    /* The firmware answers within two steps. If not, it has started again meanwhile, or the ticket has been used up: ask again. While it starts, the memory may
     * still show the firmware that ran before: only the last answer counts. */
    for (int ms = 0; ms < 20 && left_ms(end); ms++) {
      if (!e && link_same(l)) return LINK_OK;
      link_wait(l, 1);
    }
    if (!e && link_same(l)) return LINK_OK;
    if (!left_ms(end)) return e ? e : LINK_NO_ANSWER;
  }
}
int link_call(link_t *l, uint32_t what, const uint32_t *arg, link_result_t *r, int timeout_ms) {
  const uint64_t end = link_time() + (uint64_t)timeout_ms * (LINK_HZ / 1000);
  link_command_t c = {.what = what};
  uint32_t number;
  int e;
  if (arg) memcpy(c.arg, arg, sizeof c.arg);
  while ((e = link_ask(l, &c, &number)) == LINK_NOT_YET && left_ms(end)) link_wait(l, 1);
  while (!e && (e = link_result(l, number, r)) == LINK_NOT_YET && left_ms(end)) link_wait(l, left_ms(end)), e = LINK_OK;
  return e == LINK_NOT_YET ? LINK_NO_ANSWER : e;
}
