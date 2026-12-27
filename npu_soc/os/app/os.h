/* SPDX-License-Identifier: Apache-2.0
 * What the application (app.cc) needs from the operating system. linux/os_linux.c and freertos/os_freertos.c implement it, and the three hooks of
 * the NPU driver (sw/npu_cop.h); everything else is the same code on both. */
#ifndef OS_H_
#define OS_H_
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void os_out(const char *text);                                  /* console */
uint64_t os_ns(void);                                           /* time since start, monotonic */
void *os_npu_memory(size_t bytes);                              /* memory the NPU can reach, 64-byte aligned, never freed; NULL: none left */
size_t os_npu_memory_mark(size_t back_to);                      /* with 0: how much is in use; else: give everything above this mark back */
const void *os_package(size_t *bytes);                          /* script and models (run.py) */
int os_package_reachable(void);                                 /* 1: the NPU can read the package where it is, 0: files have to be copied */
/* Calls job(arg, k) for k = 0 .. n - 1 at start + k * period, from a task with the highest priority; late[k] = how much later it began, ns.
 * An activation that has been missed is made up for at once. Returns when all are done. */
int os_periodic(uint32_t period_ns, uint32_t n, void (*job)(void *arg, uint32_t k), void *arg, uint32_t *late);
void os_load(int on);                                           /* other work: tasks of lower priority that use memory and the kernel */
const char *os_name(void);
extern uint64_t os_run_ns, os_cache_ns;                         /* time spent in cop_run() so far: the NPU's, and waiting for it; a part of it: cache maintenance */
extern uint32_t os_npu_mhz, os_npu_timeout_ms;                  /* a list that takes longer is stopped */
void app_run(void);                                             /* the application, in one task or process */
#ifdef __cplusplus
}
#endif
#endif
