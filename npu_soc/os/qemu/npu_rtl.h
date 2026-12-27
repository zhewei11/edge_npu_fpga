/* SPDX-License-Identifier: Apache-2.0
 * The coprocessor's RTL as a loadable library, one per size (build_rtl.sh). The QEMU device npu_cop_dev.c opens it. */
#ifndef NPU_RTL_H_
#define NPU_RTL_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct npu_rtl_api {
  void *(*open)(uint8_t *dram, uint64_t bytes, int latency);      /* DRAM: starts at address 0; latency: cycles from a read request to its first word */
  void (*on_access)(void *npu, void (*f)(uint64_t address, uint32_t bytes, int write));      /* called for every word the NPU reads or writes */
  uint64_t (*now)(void *npu);                                     /* clock cycles so far */
  uint64_t (*run)(void *npu, uint64_t cycles);                    /* ends early when the interrupt rises; the cycles that have passed */
  uint32_t (*read)(void *npu, uint32_t reg);                      /* AXI4-Lite accesses take a few cycles */
  void (*write)(void *npu, uint32_t reg, uint32_t value);
  int (*irq)(void *npu);
  int (*idle)(void *npu);                                         /* nothing will happen until the next register access */
} npu_rtl_api;
const npu_rtl_api *npu_rtl(void);
#ifdef __cplusplus
}
#endif
#endif
