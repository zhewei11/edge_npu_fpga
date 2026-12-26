/* SPDX-License-Identifier: Apache-2.0 -- the few functions the application needs from its host. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void plat_init(void);
void plat_putc(char c);
int plat_getc(void);            /* blocking; -1 = no more input (host build) */
uint32_t plat_cycles(void);     /* free-running CPU clock counter */
uint8_t *plat_heap(uint32_t *bytes);                     /* unused on-chip memory */
uint8_t *plat_dram(uint32_t *bytes);                     /* SDRAM, NULL if there is none */
extern const uint32_t plat_clock_hz;
extern const unsigned char model_data[], model_data_end[];   /* .tflite, 16-byte aligned */
extern const unsigned char test_image[];                      /* 128x128 RGB888 */
#ifdef __cplusplus
}
#endif
