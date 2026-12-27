/* SPDX-License-Identifier: Apache-2.0
 * Runs a causal time-series network (TCN, Conv-TasNet, 1-D encoder and decoder ...) hop by hop on the coprocessor: every call takes the
 * newest input rows and returns the newest output rows, the same bytes as the .tflite model run over the whole recording. Only new
 * rows are computed; what a dilated kernel still needs of earlier ones is kept in a ring buffer per tensor.
 * The network is a "stream" file, made from the INT8 .tflite by model/stream_convert.cc. Plain C, no OS, no TFLite. */
#ifndef STREAM_H_
#define STREAM_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* ---- the file; little-endian, offsets from its start ---- */
enum { STREAM_MAGIC = 0x324d5453, STREAM_NONE = -1 };                 /* "STM2" */
enum { STREAM_CONV = 1, STREAM_DW, STREAM_ADD, STREAM_MUL, STREAM_LUT, STREAM_REQUANT, STREAM_COPY };
typedef struct {
  uint32_t magic, tensors, layers, consts, consts_at;                  /* consts: bytes of weights, biases, multipliers, shifts, tables */
  uint32_t in, out;                                                    /* tensors */
  uint32_t last;                                                       /* 1: the offline model returns only the last output row */
  float in_scale, out_scale;                                           /* real value = scale * (byte - zero) */
} stream_file_t;                                                       /* then stream_tensor_t[], stream_layer_t[], the constants (64-byte aligned) */
typedef struct {
  uint32_t rows, ch, history;                                          /* rows per frame; bytes per row; earlier rows that layers still need */
  int32_t zero;
} stream_tensor_t;
typedef struct {
  int32_t op, in, in2, out;
  int32_t in_c, out_c, k, stride, dil, pad;                            /* pad: rows before the newest ones that the first output row sees; COPY: k = byte offset in the output row */
  int32_t weights, bias, mult, shift;                                  /* offsets from consts_at, STREAM_NONE: none; LUT: weights = table */
  int32_t in_off, in2_off, out_off, act_min, act_max;
  int32_t a_mult, b_mult, out_mult, a_shift, b_shift, out_shift, left_shift;
  int32_t places;                                                      /* convolutions: places next to each other in a row, all with the same weights (such as the leads of an ECG) */
} stream_layer_t;

/* ---- the engine ---- */
typedef struct { int8_t *p; int32_t rows, ring, at; } stream_buf_t;    /* rows: new ones per hop; ring: rows in the buffer; at: where the new ones go */
typedef struct {
  const stream_file_t *file;
  const stream_tensor_t *tensor;
  const stream_layer_t *layer;
  const int8_t *consts;
  stream_buf_t *buf;
  uint32_t pinned;                                                     /* bytes of constants that stay on the chip */
  const uint64_t *lists;                                               /* stream_record(): where each phase begins, then its command lists */
  uint32_t phases, phase;                                              /* after so many hops all rings are at the same places again */
} stream_t;

/* Memory for `frames` frames per hop; it and the file must be reachable by the NPU, both 64-byte aligned. */
uint32_t stream_bytes(const void *file, int frames);
int stream_open(stream_t *s, const void *file, int frames, void *mem);  /* 0, or -1: not a stream file, or it does not run on this NPU */
void stream_reset(stream_t *s);                                        /* as if the past were silence */
int8_t *stream_in(const stream_t *s, uint32_t *bytes);                  /* where the next hop's input goes (another place every time) */
int stream_run(stream_t *s);                                           /* one hop; 0, or -1: then npu_recover() and stream_run() again, the input is still there */
/* Optional, after stream_open(): writes the command lists of all hops beforehand, one for each position of the rings, into memory within the NPU's reach
 * (64-byte aligned). From then on the host does not plan a hop any more, it only starts it. Returns the bytes that are used; 0: no room, then everything works
 * as without it. The rings are empty afterwards. Not together with another npu_pin(). */
uint32_t stream_record(stream_t *s, void *memory, uint32_t bytes);
const int8_t *stream_out(const stream_t *s, uint32_t *bytes);           /* its output, valid until the next stream_run */
#ifdef __cplusplus
}
#endif
#endif
