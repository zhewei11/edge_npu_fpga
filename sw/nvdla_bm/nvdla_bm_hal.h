/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Platform hooks of nvdla_bm. Implementations:
 *   sw/nvdla_bm/hal_xheep.c         : X-HEEP (CSB via ext peripheral MMIO, IRQ via fast interrupt
 *                                     controller line 15, tensor memory at 0xC0000000)
 *   hw/tb/nvdla_ss/tb_nvdla_ss.cpp  : host + Verilator co-simulation (L2 testbench)
 */
#ifndef NVDLA_BM_HAL_H_
#define NVDLA_BM_HAL_H_

#include <stdarg.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* NVDLA register access, `off` = byte offset in the NVDLA register space */
uint32_t nvdla_hal_reg_read(uint32_t off);
void nvdla_hal_reg_write(uint32_t off, uint32_t val);

/* tensor memory access, `addr` = NVDLA address (identical to CPU address on X-HEEP) */
void nvdla_hal_mem_read(uint32_t addr, void *dst, uint32_t len);
void nvdla_hal_mem_write(uint32_t addr, const void *src, uint32_t len);
void nvdla_hal_mem_copy(uint32_t dst, uint32_t src, uint32_t len);
/* direct pointer for byte-granular access; NULL if not memory-mapped (host) */
void *nvdla_hal_mem_ptr(uint32_t addr);

/* block until the NVDLA interrupt line is (or may be) asserted */
void nvdla_hal_wait_irq(void);
/* re-arm the interrupt after the firmware has cleared the status */
void nvdla_hal_irq_done(void);

uint64_t nvdla_hal_time(void);  /* free-running counter, any unit */
void nvdla_hal_vlog(int level, const char *fmt, va_list ap); /* level 0=err 1=warn 2=info 3=debug */

#ifdef __cplusplus
}
#endif
#endif
