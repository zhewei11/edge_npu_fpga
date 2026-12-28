/* SPDX-License-Identifier: Apache-2.0 */
#include "bsp.h"
#include <errno.h>
#include "FreeRTOSConfig.h"

#ifdef __aarch64__
enum { UART = 0xff000000 };
#else
enum { UART = 0xff010000 };                             /* UART1: UART0 is the console of Linux */
#endif
#define GICD configINTERRUPT_CONTROLLER_BASE_ADDRESS
#define GICC (GICD + configINTERRUPT_CONTROLLER_CPU_INTERFACE_OFFSET)
enum { TTC0 = 0xff110000, TTC1 = 0xff120000, TTC_MHZ = 100 };                   /* LPD_LSBUS_CLK */
enum { TTC_CLOCK = 0x00, TTC_CONTROL = 0x0c, TTC_COUNTER = 0x18, TTC_INTERVAL = 0x24, TTC_ISR = 0x54, TTC_IER = 0x60 };
enum { IOU_SCNTR = 0xff250000, IPI_RPU0 = 0xff310000, IPI_PL0 = 1 << 24 };      /* UG1087: channel 7 of the inter-processor interrupts goes to Linux */

/* ---------------------------------------------------------------- timers: an interrupt every period. The counters have 32 bits, 16 are enough here. */
static uint32_t ttc_start(uintptr_t t, uint32_t period_ns) {                    /* returns log2(clocks per count) */
  uint32_t counts = period_ns / 1000 * TTC_MHZ + period_ns % 1000 * TTC_MHZ / 1000, prescale = 0;
  while (counts > 65536) counts /= 2, prescale++;
  wr(t + TTC_CONTROL, 0x21);                            /* stop */
  wr(t + TTC_CLOCK, prescale ? (prescale - 1) << 1 | 1 : 0);
  wr(t + TTC_INTERVAL, counts - 1);
  (void)rd(t + TTC_ISR);
  wr(t + TTC_IER, 1);
  wr(t + TTC_CONTROL, 0x32);                            /* interval mode, from 0 */
  return prescale;
}
void bsp_tick_start(void) { ttc_start(TTC0, 1000000000u / configTICK_RATE_HZ), bsp_irq_enable(IRQ_TICK, configUNIQUE_INTERRUPT_PRIORITIES - 2); }
void bsp_tick_clear(void) { (void)rd(TTC0 + TTC_ISR), (void)bsp_ns(); }         /* bsp_ns: the cycle counter must not wrap unnoticed */
static uint32_t period_scale;
void bsp_period_start(uint32_t period_ns) { bsp_irq_enable(IRQ_PERIOD, configMAX_API_CALL_INTERRUPT_PRIORITY), period_scale = ttc_start(TTC1, period_ns); }
void bsp_period_clear(void) { (void)rd(TTC1 + TTC_ISR); }
uint32_t bsp_period_age(void) { return (rd(TTC1 + TTC_COUNTER) << period_scale) * (1000 / TTC_MHZ); }
void bsp_period_stop(void) { wr(TTC1 + TTC_CONTROL, 0x21), bsp_period_clear(); }

/* ---------------------------------------------------------------- time */
#ifdef __aarch64__
static uint64_t t0, hz;
static uint64_t count(void) { uint64_t c; __asm volatile("isb; mrs %0, cntpct_el0" : "=r"(c)); return c; }
uint64_t bsp_ns(void) { const uint64_t c = count() - t0; return c / hz * 1000000000u + c % hz * 1000000000u / hz; }
static void time_start(void) { __asm volatile("mrs %0, cntfrq_el0" : "=r"(hz)); t0 = count(); }
#else
static uint64_t total;                                  /* cycles; the R5 has only a 32-bit counter */
static uint32_t last, scale;                            /* ns per cycle, 2^-24 */
static uint32_t count(void) { uint32_t c; __asm volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(c)); return c; }
uint64_t bsp_ns(void) {
  uint32_t cpsr;
  __asm volatile("mrs %0, cpsr; cpsid i" : "=r"(cpsr)::"memory");
  const uint32_t c = count();
  total += c - last, last = c;
  const uint64_t t = total;
  __asm volatile("msr cpsr_c, %0" ::"r"(cpsr) : "memory");
  return (t >> 24) * scale + ((t & 0xffffff) * scale >> 24);
}
static void time_start(void) {                          /* the cycle counter's rate, measured with a timer of known rate */
  __asm volatile("mcr p15, 0, %0, c9, c12, 0" ::"r"(5));                        /* on, from 0 */
  __asm volatile("mcr p15, 0, %0, c9, c12, 1" ::"r"(1u << 31));
  ttc_start(TTC1, 500000);
  while (!(rd(TTC1 + TTC_ISR) & 1)) { }
  const uint32_t a = count();
  while (!(rd(TTC1 + TTC_ISR) & 1)) { }
  const uint32_t mhz = (count() - a + 250) / 500;
  wr(TTC1 + TTC_CONTROL, 0x21), wr(TTC1 + TTC_IER, 0);
  scale = (uint32_t)((1000ull << 24) / mhz), last = count();
}
#endif

uint64_t bsp_counter(void) {
  uint32_t high = rd(IOU_SCNTR + 4), low, before;
  do before = high, low = rd(IOU_SCNTR), high = rd(IOU_SCNTR + 4); while (high != before);
  return (uint64_t)high << 32 | low;
}
void bsp_ring_linux(void) { bsp_barrier(), wr(IPI_RPU0, IPI_PL0); }

/* ---------------------------------------------------------------- interrupt controller, console */
void bsp_irq_enable(uint32_t id, uint32_t priority) {
  *(volatile uint8_t *)(GICD + 0x400 + id) = (uint8_t)(priority << 3);
  *(volatile uint8_t *)(GICD + 0x800 + id) = 1;         /* to this processor */
  wr(GICD + 0x100 + id / 32 * 4, 1u << id % 32);
}
void bsp_start(void) {
  for (uint32_t i = 1; i < 6; i++) wr(GICD + 0x180 + i * 4, ~0u);              /* off until somebody handles them */
  wr(GICC + 4, 0xff), wr(GICC, 1), wr(GICD, 1);
  wr(UART + 0x00, 0x14);                                /* transmitter on; the boot loader has set the speed */
  time_start();
}
void bsp_print(const char *s) {
  for (; *s; s++) {
    if (*s == '\n') { while (rd(UART + 0x2c) & 16) { } wr(UART + 0x30, '\r'); }
    while (rd(UART + 0x2c) & 16) { }                    /* full */
    wr(UART + 0x30, (uint8_t)*s);
  }
}
static void print_hex(uint32_t v) { char s[10] = ""; for (int i = 7; i >= 0; i--, v >>= 4) s[i] = "0123456789abcdef"[v & 15]; s[8] = ' ', bsp_print(s); }
void bsp_stop(const char *file, int line) {
  bsp_print("\nstopped: "), bsp_print(file), bsp_print(" "), print_hex((uint32_t)line), bsp_print("\ndone, 1 failures\n");
  for (;;) { }
}
/* start_*.S: an exception nobody expects. which: number of the vector; where, why: address and syndrome */
void bsp_fault(uint32_t which, uint32_t where, uint32_t why, uint32_t address) {
  bsp_print("\nexception "), print_hex(which), print_hex(where), print_hex(why), print_hex(address), bsp_print("\ndone, 1 failures\n");
  for (;;) { }
}

/* ---------------------------------------------------------------- data cache of the R5: 32 KB, 4 ways, 32-byte lines */
#ifndef __aarch64__
#define EACH_LINE(op) for (uintptr_t e = a + n, p = a & ~(uintptr_t)31; p < e; p += 32) __asm volatile("mcr p15, 0, %0, " op ::"r"(p) : "memory")
void bsp_clean(uintptr_t a, size_t n, int drop) {
  if (drop) EACH_LINE("c7, c14, 1");
  else EACH_LINE("c7, c10, 1");
}
void bsp_drop(uintptr_t a, size_t n) { EACH_LINE("c7, c6, 1"); }
void bsp_flush(void) {
  for (uint32_t set = 0; set < 256; set++) for (uint32_t way = 0; way < 4; way++) __asm volatile("mcr p15, 0, %0, c7, c14, 2" ::"r"(way << 30 | set << 5) : "memory");
}
#endif

/* ---------------------------------------------------------------- what the C library needs */
extern char __heap_start[], __heap_end[];
void *_sbrk(ptrdiff_t n) {
  static char *end = __heap_start;
  char *const p = end;
  if (n > __heap_end - end) return errno = ENOMEM, (void *)-1;
  return end += n, p;
}
