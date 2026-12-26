/* SPDX-License-Identifier: Apache-2.0
 * Driver for npu_core (npu_soc/rtl/npu_core.v). Plain C, no OS, no TFLite dependency.
 * Every function returns 0 when the NPU did the work and -1 when the shape or address is not
 * supported; the caller then runs the reference kernel. Calls are synchronous (npu_wait inside).
 * Tensors may also lie in external memory if there is a work area (npu_set_work): they are then processed in parts that
 * are copied to and from the chip. Exceptions: npu_matvec*, npu_wsum, and convolutions with custom_row, out_step or w_step.
 * The driver has one set of static variables: one NPU per process, used by one thread at a time. */
#ifndef NPU_H_
#define NPU_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  const int8_t *in, *weights;
  int8_t *out;
  const int32_t *bias;               /* may be NULL */
  const int32_t *mult, *shift;       /* one entry per output channel; NULL: use u_mult / u_shift for all */
  int in_h, in_w, in_c, out_h, out_w, out_c;
  int k_h, k_w, s_h, s_w, pad_t, pad_l;
  int in_off, out_off, act_min, act_max;
  int32_t u_mult;
  int u_shift;
  int out_step;                      /* output elements from one pixel to the next; 0: out_c */
  int w_step;                        /* weight bytes from one filter to the next; 0: k_h * k_w * in_c */
  int custom_row, row_step;          /* custom_row = 1: input bytes from one kernel row to the next (may be 0) */
  /* The rest only on npu_cop, elsewhere npu_conv and npu_dwconv return -1. */
  int dil_h, dil_w;                  /* dilation; 0 or 1: none */
  int up_h, up_w;                    /* not 0: npu_conv is TRANSPOSE_CONV with these strides (s_h = s_w = 1), pad_t and pad_l are cut off the output */
  int ring, ring_at;                 /* not 0: the input is a ring of that many rows, and row 0 of the image is its row ring_at */
} npu_conv_t;

typedef struct {
  const int8_t *a, *b;
  int8_t *out;
  int len;
  int a_off, b_off, out_off;         /* added to the input / output values */
  int32_t a_mult, b_mult, out_mult;
  int a_shift, b_shift, out_shift;   /* TFLite convention: negative = right */
  int left_shift, act_min, act_max;
} npu_add_t;

int npu_conv(const npu_conv_t *c);        /* CONV_2D, OHWI weights */
int npu_dwconv(const npu_conv_t *c);      /* DEPTHWISE_CONV_2D, depth multiplier 1 */
int npu_dwshare(const npu_conv_t *c);     /* DEPTHWISE_CONV_2D with one kernel for all channels, every weight 8 times */
int npu_maxpool(const npu_conv_t *c);     /* MAX_POOL_2D (weights/bias/mult unused) */
int npu_avgpool(const npu_conv_t *c);     /* window sums, times u_mult / u_shift */
int npu_sumpool(const npu_conv_t *c, int32_t *sums);   /* window sums, for AVERAGE_POOL_2D and MEAN */
int npu_rowsum(const int8_t *in, int rows, int cols, int32_t *sums);   /* sum of each row, cols <= 1024 */
int npu_mul(const npu_add_t *a);          /* element-wise product: uses a_off, b_off, out_* */
/* PRELU on npu_cop, elsewhere -1. x = a + a_off;  x >= 0: x * a_mult, 2^a_shift;  x < 0: x * (b + b_off) * out_mult, 2^out_shift;  + out_off.
 * b: the slopes, period of them, repeated up to a length of slopes >= period; len is a multiple of period. */
int npu_prelu(const npu_add_t *a, int period, int slopes);
int npu_lut(const int8_t *in, int8_t *out, int len, const int32_t table[256]);   /* out = table[(uint8_t)in] */
/* out[r] = sum_c W[r * stride + c] * x[c] as INT32; x and out in on-chip memory */
int npu_matvec(const int8_t *x, const int8_t *w, int rows, int cols, int stride, int32_t *out);
/* The same without waiting, for up to npu_matvec_rows(cols) rows; npu_finish() waits for the result. */
int npu_matvec_start(const int8_t *x, const int8_t *w, int rows, int cols, int stride, int32_t *out);
int npu_matvec_rows(int cols);
void npu_finish(void);
int npu_pin(const void *p, uint32_t n);   /* npu_cop: keep n bytes of constants on the chip (0: none), -1: more than 3/4 of the local buffer; elsewhere -1 */
/* out[c] = sum_r V[r * stride + c] * w[r]; w8 holds every w[r] eight times */
int npu_wsum(const int8_t *v, int rows, int cols, int stride, const int8_t *w8, int32_t *out);
int npu_add(const npu_add_t *a);          /* element-wise INT8 add, no broadcast */
int npu_requant(const int8_t *in, int8_t *out, int len, int in_off, int out_off, int32_t mult, int shift);
/* n blocks of len bytes; source step = src_step, destination step = dst_step */
int npu_copy(const int8_t *in, int8_t *out, int len, int n, int src_step, int dst_step);
/* Copy n bytes from external memory into npu_stage at offset `at`; returns where they are, or 0. */
const int8_t *npu_stage_in(const void *src, uint32_t n, uint32_t at);
int npu_fill(int8_t *out, int8_t value, int len, int n, int dst_step);

/* ---- Tensors in external memory. The work area is on-chip memory for their parts, handed out like a stack:
 * mark, take views, release. With no work area only constants (weights, biases, operands) may be external. */
void npu_set_work(void *p, uint32_t bytes);
uint32_t npu_work_mark(void);
void npu_work_release(uint32_t mark);
uint32_t npu_work_left(void);
int npu_is_ext(const void *p);
/* On-chip version of the n bytes at p: p itself, or a copy in the work area (NULL: no room). */
const int8_t *npu_view(const int8_t *p, uint32_t n);
int8_t *npu_view_out(int8_t *p, uint32_t n);                    /* the same without reading p */
int8_t *npu_work_alloc(uint32_t n);                             /* 8-byte aligned, NULL: no room */
int npu_view_store(int8_t *p, const int8_t *view, uint32_t n);  /* write a view back; nothing to do if it is p */

/* Platform hooks (firmware: memory mapped, testbench: Verilated model). */
void npu_wr(uint32_t reg, uint32_t value);
uint32_t npu_rd(uint32_t reg);
int npu_addr(const void *p, uint32_t *addr);   /* pointer -> NPU byte address, -1 if not reachable */
void npu_wait(void);                           /* until idle; also invalidates the CPU data cache */
/* Weights and biases outside the on-chip memory are copied in chunks to npu_stage by DMA. */
#ifndef NPU_STAGE_BYTES
#define NPU_STAGE_BYTES (32 * 1024)             /* at least 17 KiB for the TFLite kernels */
#endif
extern uint8_t npu_stage[];                    /* NPU_STAGE_BYTES + 2048 + 64 bytes, on-chip; npu_cop: declare it with NPU_DMA, aligned to 64 */
/* npu_cop only, elsewhere without effect: after npu_fuse(1) convolutions, max pooling and element-wise operators may be computed later, several at a
 * time with their tensors kept on the chip. npu_sync() computes what is left; the other functions do so by themselves, but the host must call it before
 * it reads or changes a tensor. npu_fuse(0) ends this. npu_dead(): nobody will read these n bytes any more, so the result need not reach the DRAM.
 * Only tensors are followed. Weights, biases, multipliers, shifts, slopes and tables have to be constants: call npu_fuse(0) before an operator whose
 * weights are the result of another one (npu_fuser.h does). */
int npu_fuse(int on);
int npu_sync(void);
/* npu_cop only, elsewhere without effect: operators called between npu_batch(1) and npu_batch(0) go into one command list, in order, or as few as possible.
 * Every list costs the host a doorbell and an interrupt. Again the host must call npu_sync() before it reads their results or changes what they read.
 * npu_batch(0) computes them and returns 0 if all went well. Batches may be nested: the outermost one counts. Not around whole TFLite models: operators
 * that the host computes would read results that are not there yet. */
int npu_batch(int on);
void npu_dead(const void *p, uint32_t n);
/* npu_cop: when a command list ends with an error (a DRAM error, a timeout ..) results are missing, and what an operator should have written may be half
 * there. So from then on npu_error() is 1, nothing more is computed, all functions refuse and npu_sync() returns -1: the caller must not go on with the
 * reference kernel. npu_recover() makes the NPU usable again (-1: it does not answer). Then compute the whole frame again; a model with a state
 * (LSTM) has to begin again from the start of its sequence. */
int npu_error(void);
int npu_recover(void);
/* n words of memory, aligned to 64 bytes, in which the command lists of npu_fuse() are kept. If the same operators come again with the same addresses
 * (the next frame), their lists are sent again: the host does not have to plan them again. Needs what cop_run() needs of a list. 0: none.
 * Call it again if cop_map() begins to give other addresses. */
void npu_replay(uint64_t *memory, uint32_t n);
int npu_widen(const int8_t *in, int8_t *out, int n, int ic, int oc, int value);  /* n pixels of ic channels -> oc, the new ones = value; -1: use npu_fill, npu_copy */
int npu_enlarge(const int8_t *in, int8_t *out, int h, int w, int ch, int sy, int sx, int half);     /* RESIZE_BILINEAR to sy * h, sx * w; half: pixel centres; -1: not possible */
int npu_dma_start(void *dst, const void *ext, uint32_t bytes);   /* word aligned; -1 if ext is not in DRAM */
int npu_dma_store(void *ext, const void *src, uint32_t bytes);   /* the other direction */
void npu_dma_wait(void);                       /* also invalidates the CPU data cache */

extern uint32_t npu_busy_cycles;               /* accumulated NPU cycles, for profiling */
extern uint32_t npu_lists;                     /* npu_cop: command lists sent; every one costs the host a doorbell and an interrupt */

/* Static data that the NPU itself reads or writes. Where it cannot reach all of the memory (a Linux process), build with -DNPU_DMA_SECTION: all of it is
 * then in the section npu_dma, and the platform puts DMA memory under its pages before the first use (docs/npu_coprocessor.md). */
#ifndef NPU_DMA_SECTION
#define NPU_DMA
#elif defined(__APPLE__)
#define NPU_DMA __attribute__((section("__DATA,npu_dma"), aligned(64)))
#else
#define NPU_DMA __attribute__((section("npu_dma"), aligned(64)))
#endif
#ifdef __cplusplus
}
#endif
#endif
