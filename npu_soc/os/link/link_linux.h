/* SPDX-License-Identifier: Apache-2.0
 * The link (link.h) for a program on Linux, on top of /dev/r5link (linux/r5_link_drv.c).
 *
 *   link_t l;                                          // a program that controls: one at a time
 *   if (link_open(&l, NULL) || link_attach(&l, 1000)) ...
 *   link_call(&l, LINK_CMD_START, NULL, &r, 100);
 *   for (;;) { picture and its link_time(); network; link_send(&l, &target); while (!link_next(&l, &state)) log(state); }
 *
 *   link_t w;                                          // programs that only look: any number
 *   if (link_watch(&w, NULL) || link_look(&w)) ...
 *   for (;;) if (link_next(&w, &state)) link_wait(&w, 100); else log(state);
 *
 * A child process (fork) cannot use the link of its parent; it opens its own. */
#ifndef LINK_LINUX_H_
#define LINK_LINUX_H_
#include "link.h"
#ifdef __cplusplus
extern "C" {
#endif
/* LINK_OK or LINK_NO_DEVICE; then errno says why: EBUSY: another program controls. device: NULL is /dev/r5link */
int link_open(link_t *l, const char *device);
int link_watch(link_t *l, const char *device);
void link_close(link_t *l);
/* Until the firmware works with this program. LINK_NOT_YET: no firmware; LINK_OTHER_LAYOUT: it was built with another link_messages.h; LINK_NO_ANSWER */
int link_attach(link_t *l, int timeout_ms);
/* Sleeps until the firmware has rung since the last call, at most so long. 1: it has rung. It rings for answers, when its status changes and every LINK_RING_STATES states */
int link_wait(link_t *l, int timeout_ms);
/* A command and its answer; arg: 6 words or NULL. LINK_OK, LINK_RESTARTED (attach again) or LINK_NO_ANSWER; r->error is the firmware's own answer */
int link_call(link_t *l, uint32_t what, const uint32_t *arg, link_result_t *r, int timeout_ms);
/* The clock of all time stamps, LINK_HZ: the firmware reads the same counter */
static inline uint64_t link_time(void) { uint64_t t; __asm volatile("isb; mrs %0, cntvct_el0" : "=r"(t)::"memory"); return t; }
#ifdef __cplusplus
}
#endif
#endif
