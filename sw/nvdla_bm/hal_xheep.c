/* SPDX-License-Identifier: Apache-2.0 */
/*
 * nvdla_bm platform layer for X-HEEP (cv32e40p) + NVDLA nv_small (edge_npu_fpga SoC).
 *
 *   NVDLA registers : EXT_PERIPHERAL_START_ADDRESS (0x200C0000), 256 KiB, 32-bit accesses
 *   tensor memory   : 0xC0000000, 2 MiB, CPU address == NVDLA address
 *   interrupt       : fast interrupt controller input 15 (intr_ext_peripheral_i), mcause 31
 *
 * The interrupt is consumed without a trap handler: the CPU sleeps in WFI with the FIC
 * line enabled in `mie` (WFI wakes on mip & mie even when mstatus.MIE = 0) and polls the
 * FIC pending bit. Build with -DNVDLA_HAL_POLL to busy-poll instead of sleeping.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "core_v_mini_mcu.h"
#include "csr.h"
#include "csr_registers.h"
#include "fast_intr_ctrl_regs.h"
#include "nvdla_bm_hal.h"

#ifndef NVDLA_BM_LOG_LEVEL
#define NVDLA_BM_LOG_LEVEL 1
#endif
#ifndef NVDLA_HAL_IRQ_TIMEOUT_CYCLES
#define NVDLA_HAL_IRQ_TIMEOUT_CYCLES 0 /* 0 = wait forever (nvdla_bm counts wake-ups) */
#endif

#define NVDLA_CSB_BASE EXT_PERIPHERAL_START_ADDRESS
#define FIC_BASE FAST_INTR_CTRL_START_ADDRESS
#define FIC_NVDLA_BIT 15u               /* kExt_peri_fic_e */
#define MIE_FAST_NVDLA (1u << (16 + FIC_NVDLA_BIT))

#define REG32(a) (*(volatile uint32_t *)(uintptr_t)(a))

static int hal_ready;

static void hal_init_once(void) {
  if (hal_ready) return;
  hal_ready = 1;
  /* mcycle / minstret run (cv32e40p resets mcountinhibit with them stopped) */
  CSR_CLEAR_BITS(CSR_REG_MCOUNTINHIBIT, 0x5);
  REG32(FIC_BASE + FAST_INTR_CTRL_FAST_INTR_CLEAR_REG_OFFSET) = 1u << FIC_NVDLA_BIT;
  REG32(FIC_BASE + FAST_INTR_CTRL_FAST_INTR_ENABLE_REG_OFFSET) |= 1u << FIC_NVDLA_BIT;
  CSR_SET_BITS(CSR_REG_MIE, MIE_FAST_NVDLA);
}

uint32_t nvdla_hal_reg_read(uint32_t off) { return REG32(NVDLA_CSB_BASE + off); }

void nvdla_hal_reg_write(uint32_t off, uint32_t val) {
  hal_init_once();
  REG32(NVDLA_CSB_BASE + off) = val;
}

/* Tensor memory sits behind a clock-domain crossing: every access costs ~10 bus cycles,
 * so move whole words whenever both sides are aligned. */
void nvdla_hal_mem_read(uint32_t addr, void *dst, uint32_t len) {
  const volatile uint8_t *s = (const volatile uint8_t *)(uintptr_t)addr;
  uint8_t *d = (uint8_t *)dst;
  if ((((uintptr_t)s | (uintptr_t)d) & 3u) == 0) {
    for (; len >= 4; len -= 4, s += 4, d += 4) *(uint32_t *)d = *(const volatile uint32_t *)s;
  }
  while (len--) *d++ = *s++;
}

void nvdla_hal_mem_write(uint32_t addr, const void *src, uint32_t len) {
  volatile uint8_t *d = (volatile uint8_t *)(uintptr_t)addr;
  const uint8_t *s = (const uint8_t *)src;
  if ((((uintptr_t)s | (uintptr_t)d) & 3u) == 0) {
    for (; len >= 4; len -= 4, s += 4, d += 4) *(volatile uint32_t *)d = *(const uint32_t *)s;
  }
  while (len--) *d++ = *s++;
}

void nvdla_hal_mem_copy(uint32_t dst, uint32_t src, uint32_t len) {
  volatile uint8_t *d = (volatile uint8_t *)(uintptr_t)dst;
  const volatile uint8_t *s = (const volatile uint8_t *)(uintptr_t)src;
  if (((dst | src) & 3u) == 0) {
    for (; len >= 4; len -= 4, s += 4, d += 4) *(volatile uint32_t *)d = *(const volatile uint32_t *)s;
  }
  while (len--) *d++ = *s++;
}

void *nvdla_hal_mem_ptr(uint32_t addr) { return (void *)(uintptr_t)addr; }

void nvdla_hal_wait_irq(void) {
  hal_init_once();
  volatile uint32_t *pending = &REG32(FIC_BASE + FAST_INTR_CTRL_FAST_INTR_PENDING_REG_OFFSET);
#if NVDLA_HAL_IRQ_TIMEOUT_CYCLES
  uint64_t t0 = nvdla_hal_time();
#endif
  while (!(*pending & (1u << FIC_NVDLA_BIT))) {
#ifndef NVDLA_HAL_POLL
    __asm__ volatile("wfi");
#endif
#if NVDLA_HAL_IRQ_TIMEOUT_CYCLES
    if (nvdla_hal_time() - t0 > NVDLA_HAL_IRQ_TIMEOUT_CYCLES) return;
#endif
  }
}

void nvdla_hal_irq_done(void) {
  /* the firmware ISR has cleared GLB_S_INTR_STATUS, so the line is low again */
  REG32(FIC_BASE + FAST_INTR_CTRL_FAST_INTR_CLEAR_REG_OFFSET) = 1u << FIC_NVDLA_BIT;
}

uint64_t nvdla_hal_time(void) {
  uint32_t hi, lo, hi2;
  do {
    CSR_READ(CSR_REG_MCYCLEH, &hi);
    CSR_READ(CSR_REG_MCYCLE, &lo);
    CSR_READ(CSR_REG_MCYCLEH, &hi2);
  } while (hi != hi2);
  return ((uint64_t)hi << 32) | lo;
}

void nvdla_hal_vlog(int level, const char *fmt, va_list ap) {
  if (level > NVDLA_BM_LOG_LEVEL) return;
  vprintf(fmt, ap);
}
