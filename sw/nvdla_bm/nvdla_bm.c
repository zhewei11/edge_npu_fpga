/*
 * nvdla_bm - bare-metal port of the NVDLA KMD firmware + offline-packed networks.
 * See nvdla_bm.h. SPDX-License-Identifier: Apache-2.0
 */
#include <string.h>

#include "nvdla_bm.h"
#include "nvdla_bm_hal.h"

/* NVDLA firmware interface (third_party/nvdla-sw/kmd/include) */
#include <nvdla_interface.h>
#include <dla_sched.h>

#ifndef NVDLA_BM_MAX_IRQ_WAITS
#define NVDLA_BM_MAX_IRQ_WAITS 100000u /* guard against a hung accelerator */
#endif
#ifndef NVDLA_BM_LOG_LEVEL
#define NVDLA_BM_LOG_LEVEL 1 /* 0=err 1=warn 2=info 3=debug */
#endif

typedef struct {
  const nvdla_net_t *net;
} bm_task_t;

static void *g_engine;
static int g_drv_ctx; /* opaque, unused */
static nvdla_bm_stats_t g_stats;

/* nv_small: 8-byte atoms, no BDMA, no Rubik, no weight compression
 * (same as nvdla_config_small in the Linux KMD) */
static struct dla_config g_cfg = {
    .atom_size = 8,
    .bdma_enable = false,
    .rubik_enable = false,
    .weight_compress_support = false,
};

/* ======================================================================
 * KMD firmware OS port (kmd/include/nvdla_interface.h)
 * ====================================================================== */
uint32_t dla_reg_read(void *driver_context, uint32_t addr) {
  (void)driver_context;
  return nvdla_hal_reg_read(addr);
}

void dla_reg_write(void *driver_context, uint32_t addr, uint32_t reg) {
  (void)driver_context;
  nvdla_hal_reg_write(addr, reg);
}

static int addr_of(void *task_data, uint64_t index, uint32_t *out) {
  const bm_task_t *t = (const bm_task_t *)task_data;
  if (t == NULL || index >= t->net->num_addresses) return -1;
  *out = t->net->addresses[index];
  return 0;
}

int32_t dla_data_read(void *driver_context, void *task_data, uint64_t src, void *dst, uint32_t size,
                      uint64_t offset) {
  uint32_t base;
  (void)driver_context;
  if (addr_of(task_data, src, &base)) return -1;
  nvdla_hal_mem_read(base + (uint32_t)offset, dst, size);
  return 0;
}

int32_t dla_data_write(void *driver_context, void *task_data, void *src, uint64_t dst, uint32_t size,
                       uint64_t offset) {
  uint32_t base;
  (void)driver_context;
  if (addr_of(task_data, dst, &base)) return -1;
  nvdla_hal_mem_write(base + (uint32_t)offset, src, size);
  return 0;
}

int32_t dla_get_dma_address(void *driver_context, void *task_data, int16_t index, void *dst_ptr,
                            uint32_t destination) {
  uint32_t a;
  uint64_t *dst = (uint64_t *)dst_ptr;
  (void)driver_context;
  if (index < 0 || addr_of(task_data, (uint64_t)index, &a)) return -1;
  /* CPU-side "addresses" are address-list indices, resolved in dla_data_read/write
   * (same convention as the Linux port) */
  *dst = (destination == DESTINATION_PROCESSOR) ? (uint64_t)index : (uint64_t)a;
  return 0;
}

int64_t dla_get_time_us(void) { return (int64_t)nvdla_hal_time(); }

void *dla_memset(void *src, int ch, uint64_t len) { return memset(src, ch, (size_t)len); }
void *dla_memcpy(void *dest, const void *src, uint64_t len) { return memcpy(dest, src, (size_t)len); }

#define DEF_LOG(fn, lvl)                       \
  void fn(const char *str, ...) {              \
    if (lvl > NVDLA_BM_LOG_LEVEL) return;      \
    va_list ap;                                \
    va_start(ap, str);                         \
    nvdla_hal_vlog(lvl, str, ap);              \
    va_end(ap);                                \
  }
DEF_LOG(dla_error, 0)
DEF_LOG(dla_warn, 1)
DEF_LOG(dla_info, 2)
DEF_LOG(dla_debug, 3)

/* ======================================================================
 * runtime
 * ====================================================================== */
int nvdla_bm_init(void) { return dla_register_driver(&g_engine, &g_drv_ctx); }

const nvdla_bm_stats_t *nvdla_bm_last_stats(void) { return &g_stats; }

int nvdla_bm_run(const nvdla_net_t *net) {
  bm_task_t task = {.net = net};
  uint32_t complete = 0;
  int32_t err;
  uint32_t waits = 0;
  uint64_t t0 = nvdla_hal_time();

  g_stats.irqs = 0;
  /* the firmware decrements dependency counts in place: restore them */
  nvdla_hal_mem_copy(net->dep_graph_addr, net->dep_graph_pristine, net->dep_graph_size);

  err = dla_execute_task(g_engine, &task, &g_cfg);
  if (err) {
    dla_error("nvdla_bm: dla_execute_task(%s) failed: %d\n", net->name, (int)err);
    return (int)err;
  }
  while (!complete) {
    nvdla_hal_wait_irq();
    dla_isr_handler(g_engine);
    nvdla_hal_irq_done();
    g_stats.irqs++;
    err = dla_process_events(g_engine, &complete);
    if (err) break;
    if (++waits > NVDLA_BM_MAX_IRQ_WAITS) {
      dla_error("nvdla_bm: %s timed out\n", net->name);
      err = -2;
      break;
    }
  }
  dla_clear_task(g_engine);
  g_stats.cycles = nvdla_hal_time() - t0;
  return (int)err;
}

const nvdla_tensor_t *nvdla_bm_tensor(const nvdla_net_t *net, const char *name) {
  for (int i = 0; i < net->num_tensors; i++)
    if (strcmp(net->tensors[i].name, name) == 0) return &net->tensors[i];
  return NULL;
}

static const nvdla_tensor_t *nth_kind(const nvdla_net_t *net, uint8_t kind, int idx) {
  for (int i = 0; i < net->num_tensors; i++)
    if (net->tensors[i].kind == kind && idx-- == 0) return &net->tensors[i];
  return NULL;
}
const nvdla_tensor_t *nvdla_bm_input(const nvdla_net_t *net, int idx) {
  return nth_kind(net, NVDLA_TENSOR_INPUT, idx);
}
const nvdla_tensor_t *nvdla_bm_output(const nvdla_net_t *net, int idx) {
  return nth_kind(net, NVDLA_TENSOR_OUTPUT, idx);
}

void nvdla_bm_pack_input_u8(const nvdla_tensor_t *t, const uint8_t *rgb, int img_h, int img_w, int stride,
                            int transpose) {
  /* tensor row r, column q <- image (y,x) = transpose ? (q, r) : (r, q) */
  uint32_t line[2 * 64]; /* up to 64 atoms per chunk */
  for (int r = 0; r < t->h; r++) {
    uint32_t dst = t->addr + (uint32_t)r * t->line_stride;
    for (int q0 = 0; q0 < t->w; q0 += 64) {
      int n = t->w - q0 < 64 ? t->w - q0 : 64;
      for (int k = 0; k < n; k++) {
        int q = q0 + k;
        int y = transpose ? q : r, x = transpose ? r : q;
        const uint8_t *p = (y < img_h && x < img_w) ? rgb + y * stride + 3 * x : NULL;
        uint32_t v = 0;
        if (p) v = (uint32_t)(uint8_t)(p[0] - 128) | ((uint32_t)(uint8_t)(p[1] - 128) << 8) |
                   ((uint32_t)(uint8_t)(p[2] - 128) << 16);
        line[2 * k] = v;
        line[2 * k + 1] = 0;
      }
      nvdla_hal_mem_write(dst + (uint32_t)q0 * 8u, line, (uint32_t)n * 8u);
    }
  }
}

int8_t nvdla_bm_get_i8(const nvdla_tensor_t *t, int c, int y, int x) {
  uint32_t a = t->addr + (uint32_t)(c >> 3) * t->surf_stride + (uint32_t)y * t->line_stride +
               (uint32_t)x * 8u + (uint32_t)(c & 7);
  const int8_t *p = (const int8_t *)nvdla_hal_mem_ptr(a);
  int8_t v;
  if (p) return *p;
  nvdla_hal_mem_read(a, &v, 1);
  return v;
}
