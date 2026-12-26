/* SPDX-License-Identifier: Apache-2.0 */
/*
 * edge_npu_fpga face detection on X-HEEP + NVDLA nv_small.
 *
 * Before `main` runs, the packed network image (build/dla_image/dla_image.bin) must be in
 * tensor memory at DLA_MEM_BASE and a 320x240 RGB frame at DLA_BUF_FRAME_ADDR:
 *   FPGA : GDB `restore <file> binary <addr>` (scripts/fpga/run_face_detect.gdb)
 *   sim  : the testbench back-door loads them (hw/tb/xheep_nvdla)
 *
 * Build options (COMPILER_FLAGS):
 *   -DAPP_NET_TEST=<idx>  run only network <idx> on the input tensor already in memory and
 *                         print a checksum of its outputs (RTL simulation self-test)
 *   -DAPP_CPU_HZ=<hz>     X-HEEP clock for the ms figures (default 15 MHz, ZCU104 default)
 *   -DAPP_RUNS=<n>        repeat the detection n times (timing)
 */
#include <stdint.h>
#include <stdio.h>

#include "dla_nets.h"
#include "mtcnn.h"
#include "nvdla_bm.h"
#include "nvdla_bm_hal.h"

#ifndef APP_CPU_HZ
#define APP_CPU_HZ 15000000u
#endif
#ifndef APP_RUNS
#define APP_RUNS 1
#endif

#define CYC_TO_US(c) ((uint32_t)((uint64_t)(c) * 1000000u / APP_CPU_HZ))

static uint32_t fnv1a(uint32_t h, const volatile uint8_t *p, uint32_t n) {
  while (n--) h = (h ^ *p++) * 16777619u;
  return h;
}

static int selftest(void) {
  uint32_t ver = nvdla_hal_reg_read(0x0000); /* GLB_S_NVDLA_HW_VERSION */
  volatile uint32_t *scratch = (volatile uint32_t *)DLA_SCRATCH_BASE;
  scratch[0] = 0xA5A55A5Au;
  scratch[1] = 0x01234567u;
  ((volatile uint8_t *)scratch)[5] = 0xEE;
  int ok = scratch[0] == 0xA5A55A5Au && scratch[1] == 0x0123EE67u;
  printf("[app] NVDLA HW version 0x%08x, tensor memory %s\n", (unsigned)ver, ok ? "ok" : "FAILED");
  return ok ? 0 : -1;
}

#ifdef APP_NET_TEST
static int net_test(int idx) {
  const nvdla_net_t *net = &dla_nets[idx];
  uint64_t t0 = nvdla_hal_time();
  int rc = nvdla_bm_run(net);
  uint64_t t1 = nvdla_hal_time();
  printf("[app] %s rc=%d cpu_cycles=%u irqs=%u\n", net->name, rc, (unsigned)(t1 - t0),
         (unsigned)nvdla_bm_last_stats()->irqs);
  for (int i = 0; i < net->num_tensors; i++) {
    const nvdla_tensor_t *t = &net->tensors[i];
    if (t->kind != NVDLA_TENSOR_OUTPUT) continue;
    uint32_t h = fnv1a(2166136261u, (const volatile uint8_t *)nvdla_hal_mem_ptr(t->addr), t->size);
    printf("[app]   output %s %u bytes fnv1a 0x%08x\n", t->name, (unsigned)t->size, (unsigned)h);
  }
  return rc;
}
#endif

int main(void) {
  printf("\n[app] edge_npu_fpga: X-HEEP + NVDLA nv_small, MTCNN face detection\n");
  if (selftest()) return 1;
  if (nvdla_bm_init()) {
    printf("[app] nvdla_bm_init failed\n");
    return 2;
  }

#ifdef APP_NET_TEST
  return net_test(APP_NET_TEST) ? 3 : 0;
#else
  static mtcnn_face_t faces[8];
  mtcnn_stats_t st;
  int n = 0;
  for (int run = 0; run < APP_RUNS; run++) {
    n = mtcnn_detect((const uint8_t *)DLA_BUF_FRAME_ADDR, DLA_FRAME_H, DLA_FRAME_W, faces, 8, &st);
    printf("[app] run %d: %d face(s), %u us total (P-Net pre %u / NVDLA %u / post %u, R-Net %u, O-Net %u)\n",
           run, n, (unsigned)CYC_TO_US(st.t_total), (unsigned)CYC_TO_US(st.t_pnet_pre),
           (unsigned)CYC_TO_US(st.t_pnet_dla), (unsigned)CYC_TO_US(st.t_pnet_post),
           (unsigned)CYC_TO_US(st.t_rnet), (unsigned)CYC_TO_US(st.t_onet));
  }
  printf("[app] candidates: P-Net %u, R-Net in %u -> %u, O-Net in %u\n", (unsigned)st.pnet_boxes,
         (unsigned)st.rnet_in, (unsigned)st.rnet_boxes, (unsigned)st.onet_in);
  for (int i = 0; i < n; i++) {
    const mtcnn_box_t *b = &faces[i].box;
    /* integer printing: newlib-nano printf has no %f */
    /* FACE idx x1 y1 x2 y2 (x10 px) score (x1e4) then 5 landmark x, 5 landmark y (x10 px);
     * tools/sim/cosim_check.py app --uart parses this line. */
    printf("FACE %d %d %d %d %d %d", i, (int)(b->x1 * 10), (int)(b->y1 * 10), (int)(b->x2 * 10),
           (int)(b->y2 * 10), (int)(b->score * 10000));
    for (int k = 0; k < 10; k++) printf(" %d", (int)(faces[i].pts[k] * 10));
    printf("\n");
  }
  return 0;
#endif
}
