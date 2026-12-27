/* SPDX-License-Identifier: Apache-2.0
 * Driver of the stand-alone coprocessor (npu_soc/rtl/cop/npu_cop.v). It implements the operators of npu.h, so the TFLite kernels
 * (npu_kernels*.cc) work with either npu.c (NPU on the CPU's memory) or npu_cop.c.
 *
 * Here every tensor is in DRAM. A call writes commands into a list: which pieces to load into the NPU's local buffer, the
 * engines' registers, what to store. The host rings the doorbell once per list and never touches the local buffer.
 * The size of the NPU (array, engines, buffers) is read from it: the same driver works for all of them. */
#ifndef NPU_COP_H_
#define NPU_COP_H_
#include "npu.h"
#ifdef __cplusplus
extern "C" {
#endif
#ifndef COP_LIST_WORDS
#define COP_LIST_WORDS 4096                    /* a longer operator is run as several lists */
#endif
enum { COP_NOP, COP_REG, COP_LOAD, COP_STORE, COP_WAIT, COP_SIGNAL, COP_END };                                  /* opcodes */
enum { COP_CORE = 1, COP_LOADS = 2, COP_STORES = 4, COP_ALL = 7, COP_SLOT = 8, COP_STORED = 16 };
                                                /* WAIT; SLOT: the last job started is being computed; STORED: all stores but the last are done */
enum { COP_ID = 0, COP_CONFIG = 4, COP_STATUS = 8, COP_IRQ_ENABLE = 0xc, COP_IRQ_STATUS = 0x10, COP_FENCE = 0x14,
       COP_LIST_LO = 0x18, COP_LIST_HI = 0x1c, COP_DOORBELL = 0x20, COP_COUNT = 0x24, COP_CYCLES = 0x28, COP_CORE_CYCLES = 0x2c,
       COP_WORDS_IN = 0x30, COP_WORDS_OUT = 0x34, COP_CONFIG2 = 0x38, COP_VERSION = 0x3c, COP_REGION = 0x40,      /* + 16 * region: base lo, hi, size lo, hi */
       COP_AXI = 0x80 };                        /* AxPROT << 4 | AxCACHE */
enum { COP_IRQ_DONE = 1, COP_IRQ_SIGNAL = 2, COP_IRQ_ERROR = 4 };
enum { COP_E_OPCODE = 1, COP_E_SHORT, COP_E_REGION, COP_E_READ, COP_E_WRITE, COP_E_ABORT, COP_E_LIST };          /* STATUS[11:8] */

enum { COP_MAGIC = 0x4e505543, COP_INTERFACE = 2 };                                                              /* COP_ID; upper half of COP_VERSION */

/* 1: there is an NPU, this driver fits it, and it can reach the driver's own data. 0: all operators return -1. An application should check this once and
 * say so: with the TFLite kernels everything still works without the NPU, but slowly. */
int cop_ready(void);

/* npu_fuse.h: runs, operators in runs, others; bytes stored by runs; tensors held in strips, operators postponed, tensors with rows computed twice or exchanged, first layers folded;
 * queues run from npu_replay()'s memory */
extern struct npu_fuse_stats { uint32_t runs, fused, single, stored, strips, postponed, wide, halo, folded, replayed; } npu_fuse_stats;

/* Platform hooks. */
uint32_t cop_read(uint32_t reg);                                                /* a register, while the NPU is idle */
int cop_map(const void *p, uint32_t *region, uint64_t *offset);                 /* -1: the NPU cannot reach p */
/* Run a list: doorbell, wait for the interrupt. 0, or not 0 if it ended with an error or did not end in time; in that case the NPU must be idle again
 * when this returns: abort (COP_STATUS bit 0), wait until it is no longer busy, or reset it. */
int cop_run(const uint64_t *list, uint32_t words, uint32_t *cycles);
/* A host whose data cache the NPU does not see: there cop_run() writes back and invalidates all memory that the list names. For lists that are repeated
 * (stream.c) that is more than necessary, so with -DCOP_NOT_COHERENT it also has: cop_send(), the same without looking after the cache;
 * cop_clean(): the host has written these bytes, the NPU may use them now; cop_drop(): the NPU may have written these bytes, the host may use them now. */
#ifdef COP_NOT_COHERENT
int cop_send(const uint64_t *list, uint32_t words, uint32_t *cycles);
void cop_clean(const void *p, uint32_t n);
void cop_drop(const void *p, uint32_t n);
#else
#define cop_send cop_run
static inline void cop_clean(const void *p, uint32_t n) { (void)p, (void)n; }
static inline void cop_drop(const void *p, uint32_t n) { (void)p, (void)n; }
#endif

/* Everything computed between npu_record(memory, n) and npu_record(0, 0) is also kept as command lists in memory: n words, aligned to 64 bytes, within
 * the NPU's reach. The second call returns how many words that took; 0: it cannot be repeated (no room, an error, or the host had to compute a part).
 * npu_repeat() computes the same operators with the same addresses again; the host does not plan anything. It uses cop_send(). */
uint32_t npu_record(uint64_t *memory, uint32_t n);
int npu_repeat(const uint64_t *memory);
#ifdef __cplusplus
}
#endif
#endif
