/* SPDX-License-Identifier: Apache-2.0 */
#include "stream.h"
#include <stddef.h>
#include <string.h>
#include "npu_cop.h"

static uint32_t up64(uint32_t n) { return (n + 63) & ~63u; }
static int ring_rows(const stream_tensor_t *t, int frames) {           /* whole hops, so that new rows are never split; a power of two, so that all rings repeat together soon */
  const uint32_t n = t->rows * (uint32_t)frames;
  uint32_t hops = 1;
  while (hops * n < t->history + n) hops *= 2;
  return (int)(hops * n);
}
static const stream_tensor_t *tensors(const stream_file_t *f) { return (const stream_tensor_t *)(f + 1); }

uint32_t stream_bytes(const void *file, int frames) {
  const stream_file_t *f = (const stream_file_t *)file;
  uint32_t n = up64(f->tensors * (uint32_t)sizeof(stream_buf_t));
  for (uint32_t i = 0; i < f->tensors; i++) n += up64((uint32_t)ring_rows(tensors(f) + i, frames) * tensors(f)[i].ch);
  return n;
}

void stream_reset(stream_t *s) {
  for (uint32_t i = 0; i < s->file->tensors; i++) {
    stream_buf_t *b = s->buf + i;
    const uint32_t n = (uint32_t)b->ring * s->tensor[i].ch;
    cop_drop(b->p, n), memset(b->p, (int8_t)s->tensor[i].zero, n), cop_clean(b->p, n);
    b->at = 0;
  }
  s->phase = 0;
}

static const int32_t *words_at(const stream_t *s, int32_t at) { return at == STREAM_NONE ? 0 : (const int32_t *)(s->consts + at); }

/* the newest rows of a tensor */
static int8_t *newest(const stream_t *s, int32_t t) { return s->buf[t].p + (ptrdiff_t)s->buf[t].at * (ptrdiff_t)s->tensor[t].ch; }

static int run(const stream_t *s, const stream_layer_t *l) {
  const stream_buf_t *in = s->buf + l->in, *out = s->buf + l->out;
  if (l->op == STREAM_CONV || l->op == STREAM_DW) {
    npu_conv_t c = {0};
    c.in = in->p, c.in_h = l->pad + in->rows, c.in_w = l->places, c.in_c = l->in_c;
    if (in->ring > in->rows) c.ring = in->ring, c.ring_at = (in->at + in->ring - l->pad) % in->ring;
    c.out = newest(s, l->out), c.out_h = out->rows * (int)s->tensor[l->out].ch / (l->out_c * l->places), c.out_w = l->places, c.out_c = l->out_c;     /* a decoder's row is `stride` rows of the output */
    c.k_h = l->k, c.k_w = 1, c.s_h = l->stride, c.s_w = 1, c.dil_h = l->dil, c.dil_w = 1;
    c.weights = s->consts + l->weights, c.bias = words_at(s, l->bias), c.mult = words_at(s, l->mult), c.shift = words_at(s, l->shift);
    c.in_off = l->in_off, c.out_off = l->out_off, c.act_min = l->act_min, c.act_max = l->act_max, c.u_mult = l->out_mult, c.u_shift = l->out_shift;
    return l->op == STREAM_CONV ? npu_conv(&c) : npu_dwconv(&c);
  }
  const int len = in->rows * l->in_c;
  if (l->op == STREAM_LUT) return npu_lut(newest(s, l->in), newest(s, l->out), len, words_at(s, l->weights));
  if (l->op == STREAM_REQUANT) return npu_requant(newest(s, l->in), newest(s, l->out), len, l->in_off, l->out_off, l->out_mult, l->out_shift);
  if (l->op == STREAM_COPY) return npu_copy(newest(s, l->in), newest(s, l->out) + l->k, l->in_c, in->rows, l->in_c, l->out_c);
  if (l->op == STREAM_ADD || l->op == STREAM_MUL) {
    npu_add_t a = {0};
    a.a = newest(s, l->in), a.b = newest(s, l->in2), a.out = newest(s, l->out), a.len = len;
    a.a_off = l->in_off, a.b_off = l->in2_off, a.out_off = l->out_off, a.act_min = l->act_min, a.act_max = l->act_max;
    a.a_mult = l->a_mult, a.b_mult = l->b_mult, a.out_mult = l->out_mult, a.a_shift = l->a_shift, a.b_shift = l->b_shift, a.out_shift = l->out_shift;
    a.left_shift = l->left_shift;
    return l->op == STREAM_ADD ? npu_add(&a) : npu_mul(&a);
  }
  return -1;
}

/* Everything of a hop goes into command lists that follow each other; the host only waits for the end. After an error the rings stay where they are:
 * a hop writes only new rows, so the past is intact and the same hop can be computed again. */
int stream_run(stream_t *s) {
  uint32_t n;
  int rc = 0;
  if (s->lists) {
    const int8_t *const in = stream_in(s, &n);
    cop_clean(in, n);
    if (npu_repeat(s->lists + s->lists[s->phase])) return -1;
    const int8_t *const out = stream_out(s, &n);
    cop_drop(out, n), s->phase = (s->phase + 1) % s->phases;
  } else {
    npu_batch(1);
    for (uint32_t i = 0; i < s->file->layers && !rc; i++) rc = run(s, s->layer + i);
    if (npu_batch(0) || rc) return -1;
  }
  for (uint32_t i = 0; i < s->file->tensors; i++) s->buf[i].at = (s->buf[i].at + s->buf[i].rows) % s->buf[i].ring;
  return 0;
}
uint32_t stream_record(stream_t *s, void *memory, uint32_t bytes) {
  uint64_t *const m = (uint64_t *)memory;
  const uint32_t room = bytes / 8;
  uint32_t at, n = 1;
  s->lists = 0, s->phases = 1;
  for (uint32_t i = 0; i < s->file->tensors; i++) if ((uint32_t)(s->buf[i].ring / s->buf[i].rows) > s->phases) s->phases = (uint32_t)(s->buf[i].ring / s->buf[i].rows);
  at = (s->phases + 7) & ~7u;
  stream_reset(s);
  for (uint32_t i = 0; i < s->phases && n; i++, at += n) {
    if (at >= room) { n = 0; break; }
    npu_record(m + at, room - at);
    const int rc = stream_run(s);
    n = npu_record(0, 0), m[i] = at;
    if (rc) n = 0;
  }
  if (n) cop_clean(m, at * 8), s->lists = m;
  stream_reset(s);
  return n ? at * 8 : 0;
}
int8_t *stream_in(const stream_t *s, uint32_t *bytes) {
  if (bytes) *bytes = (uint32_t)s->buf[s->file->in].rows * s->tensor[s->file->in].ch;
  return newest(s, (int32_t)s->file->in);
}
const int8_t *stream_out(const stream_t *s, uint32_t *bytes) {
  if (bytes) *bytes = (uint32_t)s->buf[s->file->out].rows * s->tensor[s->file->out].ch;
  return s->buf[s->file->out].p;                                       /* no layer reads the output: its ring is one hop long */
}

int stream_open(stream_t *s, const void *file, int frames, void *mem) {
  const stream_file_t *f = (const stream_file_t *)file;
  int8_t *p = (int8_t *)mem;
  if (f->magic != STREAM_MAGIC || frames < 1) return -1;
  s->lists = 0, s->phases = 1, s->phase = 0;
  s->file = f, s->tensor = tensors(f), s->layer = (const stream_layer_t *)(s->tensor + f->tensors), s->consts = (const int8_t *)file + f->consts_at;
  s->buf = (stream_buf_t *)mem, p += up64(f->tensors * (uint32_t)sizeof(stream_buf_t));
  for (uint32_t i = 0; i < f->tensors; i++) {
    stream_buf_t *b = s->buf + i;
    b->p = p, b->rows = (int32_t)(s->tensor[i].rows * (uint32_t)frames), b->ring = ring_rows(s->tensor + i, frames);
    p += up64((uint32_t)b->ring * s->tensor[i].ch);
  }
  /* As many constants on the chip as possible: all, or the first layers'. A trial run shows whether the rest is large enough for the operators. */
  for (uint32_t n = f->consts;; n -= up64(f->consts / 16)) {
    if (n > f->consts) n = 0;
    s->pinned = n;
    stream_reset(s);
    if (npu_pin(n ? s->consts : 0, n) == 0 && stream_run(s) == 0) break;
    if (!n) return -1;
  }
  stream_reset(s);
  return 0;
}
