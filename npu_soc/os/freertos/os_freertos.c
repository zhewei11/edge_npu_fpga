/* SPDX-License-Identifier: Apache-2.0
 * os.h and the hooks of the NPU driver (sw/npu_cop.h) on FreeRTOS, for the Cortex-A53 and the Cortex-R5F. */
#include <stdio.h>
#include <string.h>
#include "FreeRTOS.h"
#include "task.h"
#include "bsp.h"
#include "npu_cop.h"
#include "../app/os.h"

enum { PERIODIC, NPU };                                 /* indices of task notifications */
enum { P_LOAD = 1, P_APP = 2, P_PERIODIC = 6 };
#define TASK(name, words) static StaticTask_t name##_tcb; static StackType_t name##_stack[words] __attribute__((aligned(16)))
#ifdef __aarch64__
#define FAST
#else
#define FAST __attribute__((section(".tcm_bss")))       /* no wait states, never evicted: what the periodic task needs */
#endif
static StaticTask_t app_tcb, periodic_tcb FAST;
static StackType_t app_stack[8192] __attribute__((aligned(16))), periodic_stack[2048] FAST __attribute__((aligned(16)));
uint64_t os_run_ns, os_cache_ns;
uint32_t os_npu_mhz = 100, os_npu_timeout_ms = 1000;

/* ---------------------------------------------------------------- NPU */
static struct { uintptr_t regs; TaskHandle_t waiting; uint32_t irq; } npu;
static size_t used;
static void npu_start(uint32_t index) {
  npu.regs = 0xa0000000 + index * 0x10000, npu.irq = IRQ_NPU0 + index;
  if (rd(npu.regs + COP_ID) != COP_MAGIC) return;       /* cop_ready() will say so */
  for (uint32_t r = 0; r < 4; r++) wr(npu.regs + COP_REGION + 16 * r + 8, 0), wr(npu.regs + COP_REGION + 16 * r + 12, 0);
  wr(npu.regs + COP_REGION, BSP_MEMORY), wr(npu.regs + COP_REGION + 4, 0), wr(npu.regs + COP_REGION + 8, BSP_MEMORY_END - BSP_MEMORY + 1u);
  wr(npu.regs + COP_AXI, BSP_COHERENT ? 0x2b : 0x23);
  wr(npu.regs + COP_IRQ_STATUS, ~0u), wr(npu.regs + COP_IRQ_ENABLE, COP_IRQ_DONE | COP_IRQ_ERROR);
  bsp_irq_enable(npu.irq, configMAX_API_CALL_INTERRUPT_PRIORITY + 1);
}
uint32_t cop_read(uint32_t reg) { return rd(npu.regs + reg); }
int cop_map(const void *p, uint32_t *region, uint64_t *offset) {
  const uintptr_t a = (uintptr_t)p;
  if (a < BSP_MEMORY || a > BSP_MEMORY_END) return -1;  /* e.g. tightly coupled memory */
  return *region = 0, *offset = a - BSP_MEMORY, 0;
}

#ifdef COP_NOT_COHERENT
/* The R5's data cache is not coherent with the NPU. What a list reads and writes is in the list: before it runs, dirty lines go to DRAM; afterwards lines that
 * the NPU has overwritten are dropped. Nobody else may use this memory meanwhile, not even other parts of the same cache lines. */
typedef void range_t(uintptr_t a, size_t n);
static void each_transfer(const uint64_t *l, uint32_t words, range_t *load, range_t *store) {
  for (const uint64_t *const end = l + words; l < end; l++) {
    const uint32_t what = (uint32_t)(l[0] >> 32) >> 24;
    if (what != COP_LOAD && what != COP_STORE) continue;
    range_t *const f = what == COP_LOAD ? load : store;
    if (f) {
      const uint32_t rows = (uint32_t)(l[1] >> 48), len = (uint32_t)(l[1] >> 24) & 0xffffff;
      const int32_t step = (int32_t)(uint32_t)l[2];
      uintptr_t a = BSP_MEMORY + (uint32_t)l[0];        /* offsets are smaller than 512 MB */
      if (step >= 0 && (uint32_t)step <= len + 32) f(a, (size_t)(rows - 1) * (uint32_t)step + len);     /* without gaps worth skipping */
      else for (uint32_t r = 0; r < rows; r++, a += (uintptr_t)(intptr_t)step) f(a, len);
    }
    l += 2;
  }
}
static size_t bytes_in, bytes_out;
static void add_in(uintptr_t a, size_t n) { (void)a, bytes_in += n; }
static void add_out(uintptr_t a, size_t n) { (void)a, bytes_out += n; }
static void clean(uintptr_t a, size_t n) { bsp_clean(a, n, 0); }
static void clean_drop(uintptr_t a, size_t n) { bsp_clean(a, n, 1); }
static int caches_before(const uint64_t *list, uint32_t words) {       /* returns: lines to drop one by one afterwards */
  bytes_in = bytes_out = 0, each_transfer(list, words, add_in, add_out);
  if (bytes_in + bytes_out + words * 8 >= BSP_CACHE) bsp_flush();      /* more than the whole cache */
  else clean((uintptr_t)list, words * 8), each_transfer(list, words, clean, clean_drop);
  return bytes_out < BSP_CACHE;
}
static void caches_after(const uint64_t *list, uint32_t words, int by_line) {
  if (by_line) each_transfer(list, words, NULL, bsp_drop);
  else bsp_flush();
}
#endif

static int send(const uint64_t *list, uint32_t words, uint32_t *cycles) {
  int error;
  npu.waiting = xTaskGetCurrentTaskHandle();
  wr(npu.regs + COP_LIST_LO, (uint32_t)(uintptr_t)list), wr(npu.regs + COP_LIST_HI, 0);
  bsp_barrier();                                        /* everything written so far is in memory before the NPU starts */
  wr(npu.regs + COP_DOORBELL, words);
  error = !ulTaskNotifyTakeIndexed(NPU, pdTRUE, pdMS_TO_TICKS(os_npu_timeout_ms));
  if (error) {                                          /* no answer: stop it, and wait until all its transfers have ended */
    wr(npu.regs + COP_STATUS, 1);
    for (int ms = 0; rd(npu.regs + COP_STATUS) & 15; ms++) { if (ms == 100) for (;;) bsp_print("the NPU does not stop\n"), vTaskDelay(1000); vTaskDelay(1); }
    ulTaskNotifyTakeIndexed(NPU, pdTRUE, 0);
  }
  const uint32_t status = rd(npu.regs + COP_STATUS);
  *cycles = rd(npu.regs + COP_CYCLES);
  return error || status >> 8 & 15 ? -1 : 0;
}
#ifndef COP_NOT_COHERENT
int cop_run(const uint64_t *list, uint32_t words, uint32_t *cycles) {
  const uint64_t t0 = bsp_ns();
  const int rc = send(list, words, cycles);
  return os_run_ns += bsp_ns() - t0, rc;
}
#else
int cop_run(const uint64_t *list, uint32_t words, uint32_t *cycles) {
  const uint64_t t0 = bsp_ns();
  const int by_line = caches_before(list, words);
  const uint64_t t1 = bsp_ns();
  const int rc = send(list, words, cycles);
  const uint64_t t2 = bsp_ns();
  caches_after(list, words, by_line);
  const uint64_t t3 = bsp_ns();
  return os_cache_ns += t1 - t0 + t3 - t2, os_run_ns += t3 - t0, rc;
}
int cop_send(const uint64_t *list, uint32_t words, uint32_t *cycles) {
  const uint64_t t0 = bsp_ns();
  const int rc = send(list, words, cycles);
  return os_run_ns += bsp_ns() - t0, rc;
}
void cop_clean(const void *p, uint32_t n) { const uint64_t t0 = bsp_ns(); bsp_clean((uintptr_t)p, n, 0); const uint64_t t = bsp_ns() - t0; os_cache_ns += t, os_run_ns += t; }
void cop_drop(const void *p, uint32_t n) { const uint64_t t0 = bsp_ns(); bsp_clean((uintptr_t)p, n, 1); const uint64_t t = bsp_ns() - t0; os_cache_ns += t, os_run_ns += t; }
#endif
void *os_npu_memory(size_t bytes) {
  bytes = (bytes + 63) & ~(size_t)63;
  if (bytes > BSP_MEMORY_END - BSP_POOL + 1u - used) return NULL;
  void *const p = (void *)(BSP_POOL + used);
  return used += bytes, p;
}
size_t os_npu_memory_mark(size_t back_to) {
  if (back_to) used = back_to == ~(size_t)0 ? 0 : back_to;
  return used;
}

/* ---------------------------------------------------------------- interrupts */
static TaskHandle_t periodic_task;
static uint32_t periods;                                /* interrupts since the timer was started */
static uint64_t period_at;                              /* the time of the last one */
void FreeRTOS_Tick_Handler(void);
void vApplicationIRQHandler(uint32_t iar) {             /* compiled without floating-point registers, which the port does not save here */
  const uint32_t id = iar & 0x3ff;
  BaseType_t woken = pdFALSE;
  if (id == npu.irq) {
    wr(npu.regs + COP_IRQ_STATUS, rd(npu.regs + COP_IRQ_STATUS));
    vTaskNotifyGiveIndexedFromISR(npu.waiting, NPU, &woken);
  } else if (id == IRQ_PERIOD) {
    bsp_period_clear();
    const uint32_t age = bsp_period_age();
    period_at = bsp_ns() - age, periods++;
    vTaskNotifyGiveIndexedFromISR(periodic_task, PERIODIC, &woken);
  } else if (id == IRQ_TICK) {
    FreeRTOS_Tick_Handler();
    return;
  }
  portYIELD_FROM_ISR(woken);
}
#ifdef __aarch64__
void vApplicationIdleHook(void) { __asm volatile("dsb sy; wfi"); }
#else
void vApplicationIdleHook(void) { }                     /* no wfi: the clock of the R5 is its cycle counter, which may stand still while the processor sleeps */
#endif
void vApplicationStackOverflowHook(TaskHandle_t t, char *name) { (void)t, bsp_print(name), bsp_stop(": stack overflow", 0); }

/* ---------------------------------------------------------------- tasks */
uint64_t os_ns(void) { return bsp_ns(); }
static struct { uint32_t period; int (*job)(void *, uint32_t, uint32_t); void *arg; TaskHandle_t caller; } per;
static void periodic(void *unused) {
  uint32_t late, k = 0;
  periods = 0, bsp_period_start(per.period);
  do {
    ulTaskNotifyTakeIndexed(PERIODIC, pdFALSE, portMAX_DELAY);
    taskENTER_CRITICAL();                               /* bsp_ns() and the timer are two clocks: counting periods in the other one would drift */
    late = (uint32_t)(bsp_ns() - period_at) + (periods - 1 - k) * per.period;
    taskEXIT_CRITICAL();
  } while (per.job(per.arg, k++, late));
  bsp_period_stop();
  xTaskNotifyGiveIndexed(per.caller, PERIODIC);
  vTaskSuspend(NULL);
  (void)unused;
}
int os_periodic(uint32_t period_ns, int (*job)(void *, uint32_t, uint32_t), void *arg) {
  per.period = period_ns, per.job = job, per.arg = arg, per.caller = xTaskGetCurrentTaskHandle();
  periodic_task = xTaskCreateStatic(periodic, "periodic", sizeof periodic_stack / sizeof *periodic_stack, NULL, P_PERIODIC, periodic_stack, &periodic_tcb);
  ulTaskNotifyTakeIndexed(PERIODIC, pdTRUE, portMAX_DELAY);
  vTaskDelete(periodic_task);
  return 0;
}

/* Other tasks: one copies memory, two wake each other. */
static TaskHandle_t other[3];
static uint8_t block[2][2 << 20];
static void copy_task(void *unused) { for (;;) memcpy(block[0], block[1], sizeof *block), memmove(block[1] + 64, block[0], sizeof *block - 64); (void)unused; }
static void ping_task(void *to) { for (;;) xTaskNotifyGiveIndexed(*(TaskHandle_t *)to, PERIODIC), ulTaskNotifyTakeIndexed(PERIODIC, pdTRUE, portMAX_DELAY); }
void os_load(int on) {
  static StaticTask_t tcb[3];
  static StackType_t stack[3][1024] __attribute__((aligned(16)));
  if (on && !other[0]) {
    vTaskSuspendAll();
    other[0] = xTaskCreateStatic(copy_task, "copy", 1024, NULL, P_LOAD, stack[0], &tcb[0]);
    for (int i = 1; i < 3; i++) other[i] = xTaskCreateStatic(ping_task, "ping", 1024, &other[3 - i], P_LOAD, stack[i], &tcb[i]);
    xTaskResumeAll();
  }
  if (!on && other[0]) for (int i = 0; i < 3; i++) vTaskDelete(other[i]), other[i] = NULL;
}

/* ---------------------------------------------------------------- program */
extern char __image_start[], __image_end[], __bss_start[], __bss_end[];
static uint64_t started;
const void *os_package(size_t *bytes) { return *bytes = 0, (const void *)BSP_PACKAGE; }
int os_package_reachable(void) { return 1; }
void os_out(const char *text) { bsp_print(text); }
const char *os_name(void) {
#ifdef __aarch64__
  return "FreeRTOS " tskKERNEL_VERSION_NUMBER " on a Cortex-A53, NPU sees the caches";
#else
  return "FreeRTOS " tskKERNEL_VERSION_NUMBER " on a Cortex-R5F, caches cleaned by software";
#endif
}
static void app(void *unused) {
  char s[160];
  snprintf(s, sizeof s, "ready %u us after start; image %u KB, static data %u KB\n", (unsigned)((bsp_ns() - started) / 1000), (unsigned)(__image_end - __image_start) / 1024,
           (unsigned)(__bss_end - __bss_start) / 1024);
  bsp_print(s);
  const uint64_t t = bsp_ns();
  vTaskDelay(11);                                       /* 10 to 11 ticks with nothing to do */
  const uint32_t us = (uint32_t)((bsp_ns() - t) / 1000), tick = 1000000 / configTICK_RATE_HZ;
  if (us < 10 * tick - tick / 10 || us > 11 * tick + tick / 10) bsp_stop("the clock and the tick do not agree, us:", (int)us);
  app_run();
  for (;;) vTaskSuspend(NULL);
  (void)unused;
}
int main(void) {
  extern void (*__init_array_start[])(void), (*__init_array_end[])(void);
  bsp_start(), started = bsp_ns();
  for (void (**f)(void) = __init_array_start; f < __init_array_end; f++) (*f)();
  npu_start(((const uint32_t *)BSP_PACKAGE)[3]);        /* struct Package in app.cc */
  xTaskCreateStatic(app, "app", sizeof app_stack / sizeof *app_stack, NULL, P_APP, app_stack, &app_tcb);
  vTaskStartScheduler();
  return 0;
}
