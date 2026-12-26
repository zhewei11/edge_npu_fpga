/* SPDX-License-Identifier: Apache-2.0 -- application and NPU driver hooks for the LiteX SoC */
#include "npu.h"
#include "platform.h"
#include <generated/csr.h>
#include <generated/mem.h>
#include <generated/soc.h>
#include <system.h>

const uint32_t plat_clock_hz = CONFIG_CLOCK_FREQUENCY;

#ifdef CSR_SDRAM_BASE
#include <generated/sdram_phy.h>
void plat_init(void) {                       /* same sequence as the LiteX BIOS (liblitedram/sdram.c) for SDR SDRAM */
  sdram_dfii_control_write(DFII_CONTROL_CKE | DFII_CONTROL_ODT | DFII_CONTROL_RESET_N);
  init_sequence();
  sdram_dfii_control_write(DFII_CONTROL_SEL);
}
static uint32_t dma_setup(const void *chip, const void *ext) {
  const uint32_t off = (uint32_t)ext - MAIN_RAM_BASE;
  while (dma_busy_read()) {}                 /* a copy somebody started and has not waited for */
  dma_src_write(off);
  dma_dst_write((uint32_t)chip - SRAM_BASE);
  return off < MAIN_RAM_SIZE;
}
int npu_dma_start(void *dst, const void *ext, uint32_t bytes) {
  if (!dma_setup(dst, ext)) return -1;
  dma_len_write(bytes);
  return 0;
}
int npu_dma_store(void *ext, const void *src, uint32_t bytes) {
  if (!dma_setup(src, ext)) return -1;
  dma_store_write(bytes);
  return 0;
}
void npu_dma_wait(void) {
  while (dma_busy_read()) {}
  flush_cpu_dcache();
}
#else
void plat_init(void) {}
int npu_dma_start(void *dst, const void *ext, uint32_t bytes) { (void)dst, (void)ext, (void)bytes; return -1; }
int npu_dma_store(void *ext, const void *src, uint32_t bytes) { (void)src, (void)ext, (void)bytes; return -1; }
void npu_dma_wait(void) {}
#endif
#if defined CSR_SDRAM_BASE || !defined NPU_NO_STAGE       /* the TFLite kernels also use it as a scratch buffer */
uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] __attribute__((aligned(8)));
#else
uint8_t npu_stage[4];
#endif
void plat_putc(char c) {
  if (c == '\n') plat_putc('\r');
  while (uart_txfull_read()) {}
  uart_rxtx_write((uint32_t)(uint8_t)c);
}
int plat_getc(void) {
  int c;
  while (uart_rxempty_read()) {}
  c = (int)uart_rxtx_read();
  uart_ev_pending_write(2);                  /* pop the receive FIFO */
  return c;
}
uint8_t *plat_heap(uint32_t *bytes) {
  extern uint8_t _end[], _fstack[];
  *bytes = (uint32_t)(_fstack - _end) - 8192;            /* what the linker script keeps for the stack */
  return _end;
}
uint8_t *plat_dram(uint32_t *bytes) {
#ifdef MAIN_RAM_BASE
  *bytes = MAIN_RAM_SIZE;
  return (uint8_t *)MAIN_RAM_BASE;
#else
  *bytes = 0;
  return 0;
#endif
}
uint32_t plat_cycles(void) {
  timer0_uptime_latch_write(1);
  return (uint32_t)timer0_uptime_cycles_read();
}

#define NPU_REG ((volatile uint32_t *)NPU_BASE)
void npu_wr(uint32_t reg, uint32_t value) { NPU_REG[reg] = value; }
uint32_t npu_rd(uint32_t reg) { return NPU_REG[reg]; }
int npu_addr(const void *p, uint32_t *addr) {
  *addr = (uint32_t)p - SRAM_BASE;
  return *addr < TCM_SIZE ? 0 : -1;
}
void npu_wait(void) {
  while (NPU_REG[0] & 1) {}
  flush_cpu_dcache();                        /* write-through cache: only stale lines to drop */
}

/* TFLite Micro platform functions */
void DebugLog(const char *format, __builtin_va_list args) { (void)args; while (*format) plat_putc(*format++); }
int DebugVsnprintf(char *b, unsigned n, const char *f, __builtin_va_list a) { return __builtin_vsnprintf(b, n, f, a); }

static void hex(const char *s, uint32_t v) {
  while (*s) plat_putc(*s++);
  for (int i = 28; i >= 0; i -= 4) plat_putc("0123456789abcdef"[(v >> i) & 15]);
}
void plat_trap(uint32_t cause, uint32_t epc) {
  hex("\nTRAP cause ", cause);
  hex(" pc ", epc);
  plat_putc('\n');
  for (;;) {}
}

/* newlib-nano copies byte by byte. Large blocks go through the NPU (4 bytes/cycle), the rest by words. */
__attribute__((optimize("no-tree-loop-distribute-patterns"))) void *memcpy(void *d, const void *s, __SIZE_TYPE__ n) {
  char *p = d;
  const char *q = s;
#if USE_NPU
  if (n >= 256 && !npu_copy((const int8_t *)s, (int8_t *)d, (int)n, 1, 0, 0)) return d;
#endif
  if ((((uint32_t)p | (uint32_t)q) & 3) == 0)
    for (; n >= 4; n -= 4, p += 4, q += 4) *(uint32_t *)p = *(const uint32_t *)q;
  while (n--) *p++ = *q++;
  return d;
}
