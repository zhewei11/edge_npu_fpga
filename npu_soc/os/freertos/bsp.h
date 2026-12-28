/* SPDX-License-Identifier: Apache-2.0
 * The parts of a Zynq UltraScale+ that the FreeRTOS firmware uses. Memory: 0x60000000 .. 0x7fefffff belongs to it, everything below to Linux, and the last
 * megabyte of the lower 2 GB to the firmware of the platform management unit (PMU). The megabyte before the package is shared with Linux (os/link/link.h):
 * start_r5.S makes it uncached, and Linux's half read-only. */
#ifndef BSP_H_
#define BSP_H_
#include <stddef.h>
#include <stdint.h>
enum { BSP_MEMORY = 0x60000000, BSP_PACKAGE = 0x68000000, BSP_POOL = 0x70000000, BSP_MEMORY_END = 0x7fefffff };      /* firmware 128 MB, script and models 128 MB, NPU 255 MB */
enum { BSP_LINK = 0x67f00000 };
enum { IRQ_TICK = 32 + 36, IRQ_PERIOD = 32 + 39, IRQ_NPU0 = 32 + 89 };         /* TTC0 and TTC1 timer 1, the NPUs on the PL's interrupts 0 and 1 */
static inline uint32_t rd(uintptr_t a) { return *(volatile uint32_t *)a; }
static inline void wr(uintptr_t a, uint32_t v) { *(volatile uint32_t *)a = v; }
static inline void bsp_barrier(void) { __asm volatile("dsb sy" ::: "memory"); }

void bsp_start(void);                                   /* clock, interrupt controller, console */
uint64_t bsp_ns(void);                                  /* time since start; also from an interrupt handler */
void bsp_print(const char *s);
void bsp_irq_enable(uint32_t id, uint32_t priority);    /* 18 .. 30 */
void bsp_period_start(uint32_t period_ns);              /* IRQ_PERIOD from now on */
void bsp_period_clear(void);
uint32_t bsp_period_age(void);                          /* ns since the last IRQ_PERIOD */
void bsp_period_stop(void);
uint64_t bsp_counter(void);                             /* the system counter, 100 MHz: Linux reads the same one as cntvct_el0 */
void bsp_ring_linux(void);                              /* interrupts Linux (linux/r5_link_drv.c); what has been written before is visible to it */
/* Data caches: a no-op on the A53, whose caches the NPU can see (HPC port). bsp_clean: before the NPU reads or writes this memory; bsp_drop: after it has
 * written, before the processor reads. bsp_flush: clean and drop everything. */
#ifdef __aarch64__
enum { BSP_COHERENT = 1, BSP_CACHE = 0, BSP_LINE = 64 };
static inline void bsp_clean(uintptr_t a, size_t n, int drop) { (void)a, (void)n, (void)drop; }
static inline void bsp_drop(uintptr_t a, size_t n) { (void)a, (void)n; }
static inline void bsp_flush(void) { }
#else
enum { BSP_COHERENT = 0, BSP_CACHE = 32768, BSP_LINE = 32 };
void bsp_clean(uintptr_t a, size_t n, int drop);
void bsp_drop(uintptr_t a, size_t n);
void bsp_flush(void);
#endif
#endif
