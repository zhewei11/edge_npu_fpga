/* SPDX-License-Identifier: Apache-2.0 */
/*
 * nvdla_bm - bare-metal NVDLA runtime for X-HEEP (and host co-simulation).
 *
 * Replaces the Linux UMD + KMD port of nvdla/sw:
 *   - the UMD work (loadable parsing, buffer allocation, address lists) is done
 *     offline by tools/nvdla/pack.py, which emits dla_image.bin + dla_nets.c
 *   - the KMD *firmware* (third_party/nvdla-sw/kmd/firmware) is used unchanged;
 *     this library provides its OS port (register/memory access, interrupts)
 *
 * Typical use:
 *     nvdla_bm_init();                       // once
 *     write input tensor (nvdla_bm_pack_input_u8 or by hand)
 *     nvdla_bm_run(&dla_nets[DLA_NET_RNET]); // blocking
 *     read output tensors (nvdla_bm_output_i8)
 */
#ifndef NVDLA_BM_H_
#define NVDLA_BM_H_

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVDLA_TENSOR_INPUT  1
#define NVDLA_TENSOR_OUTPUT 2

/* NVDLA FEATURE_X8 layout (nv_small, int8): channels are grouped by 8
 * ("surfaces"); inside a surface element (c,y,x) lives at
 *   addr + (c/8)*surf_stride + y*line_stride + x*8 + (c%8)               */
typedef struct {
  const char *name;
  uint8_t kind;          /* NVDLA_TENSOR_INPUT / NVDLA_TENSOR_OUTPUT / 0 */
  uint32_t addr;         /* NVDLA (= CPU) address in tensor memory        */
  uint32_t size;
  int32_t c, h, w;
  uint32_t line_stride;
  uint32_t surf_stride;
  float scale;           /* real value = int8 * scale                      */
} nvdla_tensor_t;

typedef struct {
  const char *name;
  uint16_t num_addresses;
  const uint32_t *addresses;   /* task address list, resolved               */
  uint32_t dep_graph_addr;     /* live dependency graph (mutated by firmware)*/
  uint32_t dep_graph_pristine; /* pristine copy, restored before every run  */
  uint32_t dep_graph_size;
  uint8_t num_tensors;
  const nvdla_tensor_t *tensors;
} nvdla_net_t;

typedef struct {
  uint32_t irqs;       /* interrupts serviced during the last run */
  uint64_t cycles;     /* HAL time units spent in nvdla_bm_run     */
} nvdla_bm_stats_t;

int nvdla_bm_init(void);
int nvdla_bm_run(const nvdla_net_t *net);
const nvdla_bm_stats_t *nvdla_bm_last_stats(void);

const nvdla_tensor_t *nvdla_bm_tensor(const nvdla_net_t *net, const char *name);
const nvdla_tensor_t *nvdla_bm_input(const nvdla_net_t *net, int idx);
const nvdla_tensor_t *nvdla_bm_output(const nvdla_net_t *net, int idx);

/* HxWx3 RGB uint8 image (row stride `stride` bytes) -> FEATURE_X8 input
 * tensor, value = pixel - 128 (scale 1/128). `transpose` writes the
 * image transposed (tensor h = image width), as MTCNN expects.        */
void nvdla_bm_pack_input_u8(const nvdla_tensor_t *t, const uint8_t *rgb, int img_h, int img_w,
                            int stride, int transpose);
/* Read one int8 element (c, y, x) of a FEATURE_X8 tensor. */
int8_t nvdla_bm_get_i8(const nvdla_tensor_t *t, int c, int y, int x);

#ifdef __cplusplus
}
#endif
#endif
