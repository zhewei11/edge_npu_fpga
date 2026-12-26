// SPDX-License-Identifier: Apache-2.0
// PC build of the application: npu_addr() refuses every pointer, so all operators run on the
// upstream reference kernels. stdin = extra frames ('I' + 49152 bytes each).
#include <stdio.h>
#include "npu.h"
#include "platform.h"
extern "C" {
const uint32_t plat_clock_hz = 1;
void plat_init(void) {}
void plat_putc(char c) { putchar(c); if (c == 10) fflush(stdout); }
int plat_getc(void) { return getchar(); }
uint32_t plat_cycles(void) { return 0; }
uint8_t *plat_heap(uint32_t *bytes) { static uint8_t mem[64 << 20]; *bytes = sizeof mem; return mem; }
uint8_t *plat_dram(uint32_t *bytes) { *bytes = 0; return 0; }
void npu_wr(uint32_t, uint32_t) {}
uint32_t npu_rd(uint32_t) { return 0; }
int npu_addr(const void*, uint32_t*) { return -1; }
void npu_wait(void) {}
uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] __attribute__((aligned(16)));
int npu_dma_start(void*, const void*, uint32_t) { return -1; }
int npu_dma_store(void*, const void*, uint32_t) { return -1; }
void npu_dma_wait(void) {}
void app_main(void);
}
int main() { app_main(); return 0; }
