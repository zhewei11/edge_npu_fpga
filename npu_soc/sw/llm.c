/* SPDX-License-Identifier: Apache-2.0 */
#include "llm.h"
#include <math.h>
#include <string.h>
#include "npu.h"
#include "platform.h"

/* Values on the residual path are Q16 in int32. Vectors entering a matrix product are quantised to INT8
 * with one float scale each. Only + - * / and sqrtf on single floats are used, a few per vector: these are
 * exactly defined by IEEE 754, so soft float on the device and the PC agree bit for bit. */

typedef struct { int32_t w, mant, rows, cols, stride, exp; } mat_t;
enum { Q, K, V, O, W1, W3, W2, MATS_PER_LAYER };
enum { BLOCK = 32 * 1024, MAX_ROWS = 512 };           /* one streamed block of weights: one NPU operation */

static const llm_file_t *F;
static const uint8_t *base;
static const mat_t *mats;
static int hs, kv_dim, ctx128;
static int8_t *qx, *w8, *kv, *kv_buf;                 /* on-chip */
static int8_t *kv_dram;
static int32_t *x, *t0, *t1, *t2, *acc;
static int32_t *kv_scale;                             /* [layer][K, V][pos], Q27 */
static uint8_t *block[2];                            /* for streaming, NULL: weights are read in place */
static uint32_t wait_cycles;

static inline int32_t mulh(int32_t a, int32_t b) { return (int32_t)(((int64_t)a * b) >> 32); }
static inline int32_t shl(int32_t v, int s) { return (int32_t)((uint32_t)v << s); }
static inline int32_t rshift(int32_t v, int s) { return (v + (1 << (s - 1))) >> s; }

/* ---- fixed point helpers */
static int32_t max_abs(const int32_t *v, int n) {
  uint32_t m = 1;
  for (int i = 0; i < n; i++) {
    const uint32_t a = v[i] < 0 ? 0u - (uint32_t)v[i] : (uint32_t)v[i];
    if (a > m) m = a;
  }
  return m > 0x7fffffff ? 0x7fffffff : (int32_t)m;
}

/* v -> INT8 with the largest magnitude at 127; returns the scale in units of v */
static float quantize(const int32_t *v, int n, int8_t *q) {
  const int32_t m = max_abs(v, n);
  const int k = __builtin_clz((uint32_t)m) - 1;                       /* m << k in [2^30, 2^31) */
  const int32_t f = (int32_t)((127ull << 47) / (uint32_t)(m << k));
  for (int i = 0; i < n; i++) q[i] = (int8_t)rshift(mulh(shl(v[i], k), f), 15);
  return (float)m / 127.0f;
}

/* s = *m * 2^(e - 31), m in [2^30, 2^31) */
static int split(float s, int32_t *m) {
  int e;
  const float f = frexpf(s, &e);
  *m = (int32_t)(f * 1073741824.0f) << 1;
  return e;
}

/* out = acc * s * mant * 2^-31 (mant == NULL: * s). |acc| < 2^27 */
static void rescale(const int32_t *a, const int32_t *mant, int n, float s, int32_t *out) {
  int32_t m;
  const int sh = (mant ? 2 : 3) - split(s, &m);
  const int r = sh < 1 ? 0 : sh > 31 ? 31 : sh, l = sh < 1 ? -sh : 0;
  const int32_t half = r ? 1 << (r - 1) : 0;
  if (mant) for (int i = 0; i < n; i++) out[i] = shl((mulh(shl(a[i], 4), mulh(m, mant[i])) + half) >> r, l);
  else for (int i = 0; i < n; i++) out[i] = shl((mulh(shl(a[i], 4), m) + half) >> r, l);
}

/* RMSNorm, then INT8: q * (returned scale) = v * weight / rms(v) */
static float norm(const int32_t *v, int which, int n, int8_t *q) {
  const int32_t *w = (const int32_t *)(base + F->norms) + which * (F->dim + 1);
  const int e = *w++, k = __builtin_clz((uint32_t)max_abs(v, n)) - 1;
  uint64_t ss = 0;
  for (int i = 0; i < n; i++) {
    const int32_t a = shl(v[i], k), b = a >> 16;
    ss += (uint32_t)(b * b);
    t0[i] = mulh(a, w[i]);
  }
  /* v = a * 2^(-k-16), weight = w * 2^(e-31), so v * weight = t0 * 2^(e-15-k) */
  const float ms = ldexpf((float)ss / (float)n, -2 * k) + 1e-5f;
  return quantize(t0, n, q) * ldexpf(1.0f, e - 15 - k) / sqrtf(ms);
}

/* ---- weights */
static int on_chip(const void *p) { uint32_t a; return !npu_addr(p, &a); }

static void matvec_cpu(const int8_t *v, const int8_t *w, int rows, int cols, int stride, int32_t *out) {
  for (int r = 0; r < rows; r++) {
    int32_t s = 0;
    for (int c = 0; c < cols; c++) s += w[r * stride + c] * v[c];
    out[r] = s;
  }
}

static void wait_dma(void) {
  const uint32_t t = plat_cycles();
  npu_dma_wait();
  wait_cycles += plat_cycles() - t;
}

static struct { int mat, row, buf; } next = {-1, 0, 0};      /* the block being fetched */
static int block_rows(const mat_t *m, int row) {
  const int op = npu_matvec_rows(m->cols);
  int n = BLOCK / m->stride & ~7;
  if (n > op) n = op;
  return n < m->rows - row ? n : m->rows - row;
}
static int fetch(int mat, int row, int buf) {
  const mat_t *m = mats + mat;
  next.mat = mat, next.row = row, next.buf = buf;
  return npu_dma_start(block[buf], base + m->w + row * m->stride, (uint32_t)(block_rows(m, row) * m->stride));
}

typedef void (*sink_t)(const int32_t *a, const int32_t *mant, int row, int n, float s, int32_t *out);
static void to_q16(const int32_t *a, const int32_t *mant, int row, int n, float s, int32_t *out) { rescale(a, mant, n, s, out + row); }

static int32_t best;
static uint32_t hash;
static int best_at;
static void to_argmax(const int32_t *a, const int32_t *mant, int row, int n, float s, int32_t *out) {
  rescale(a, mant, n, s, out);
  for (int i = 0; i < n; i++) {
    hash = hash * 31 + (uint32_t)out[i];
    if (out[i] > best) best = out[i], best_at = row + i;
  }
}

/* out = matrix * (v * s), in Q16; follow = the matrix needed after this one. Three things overlap:
 * the DMA fetches block i + 1, the NPU multiplies block i and the CPU rescales the results of block i - 1. */
static void apply(int mat, int follow, const int8_t *v, float s, sink_t sink, int32_t *out) {
  const mat_t *m = mats + mat;
  const int32_t *mant = (const int32_t *)(base + m->mant);
  int prev = 0, npu = 0, flip = 0;                                    /* rows of block i - 1, and who computes them */
  s = ldexpf(s, m->exp + 16);
  for (int row = 0, n; row < m->rows || prev; row += n, prev = n, flip = !flip) {
    const int8_t *w = (const int8_t *)base + m->w + row * m->stride;
    int32_t *a = acc + (flip ? MAX_ROWS : 0);
    n = row < m->rows ? block_rows(m, row) : 0;
    if (block[1] && n) {
      if (next.mat != mat || next.row != row) {
        wait_dma();
        fetch(mat, row, 0);
      }
      wait_dma();
      w = (const int8_t *)block[next.buf];
    }
    if (npu) npu_finish();
    if (block[1] && n) {                                              /* the other buffer is free now */
      if (row + n < m->rows) fetch(mat, row + n, !next.buf);
      else fetch(follow, 0, !next.buf);
    }
    npu = n && USE_NPU && !npu_matvec_start(v, w, n, m->cols, m->stride, a);
    if (n && !npu) matvec_cpu(v, w, n, m->cols, m->stride, a);
    if (prev) sink(acc + (flip ? 0 : MAX_ROWS), mant + row - prev, row - prev, prev, s, out);
  }
}

/* ---- transformer */
static void rotate(int32_t *v, int n, int pos) {
  const int16_t *cs = (const int16_t *)(base + F->rope) + pos * hs;
  for (int i = 0; i < n; i += hs)
    for (int j = 0; j < hs; j += 2) {
      const int32_t a = shl(v[i + j], 1), b = shl(v[i + j + 1], 1), c = shl(cs[j], 16), s = shl(cs[j + 1], 16);
      v[i + j] = mulh(a, c) - mulh(b, s);
      v[i + j + 1] = mulh(a, s) + mulh(b, c);
    }
}

/* one attention head: qh = quantised query (scale s), k / v = first row of this head, out = Q16 */
static void head(const int8_t *qh, float s, const int8_t *k, const int8_t *v, const int32_t *kmant, int n, int32_t *out) {
  const int32_t *vmant = kmant + F->ctx;
  const int32_t *e2 = (const int32_t *)(base + F->exp2);
  int32_t top = INT32_MIN;
  uint32_t sum = 0;
  if (!USE_NPU || npu_matvec(qh, k, n, hs, kv_dim, acc)) matvec_cpu(qh, k, n, hs, kv_dim, acc);
  rescale(acc, kmant, n, s, t0);
  for (int t = 0; t < n; t++) top = t0[t] > top ? t0[t] : top;
  for (int t = 0; t < n; t++) {                                       /* p = exp(score - top), Q20 */
    const int32_t d = top - t0[t];
    int32_t p = 0;
    if (d < 14 << 16) {
      const int32_t u = mulh(d << 11, 3025551);                       /* d / ln 2, Q16 */
      p = e2[(u >> 8) & 255] >> (u >> 16);
    }
    sum += (uint32_t)p;
    t0[t] = mulh(p << 10, vmant[t]);                                  /* times the scale of value row t */
  }
  const float sw = quantize(t0, n, qx) * 0.03125f / (float)sum;       /* t0 = p * scale * 2^5 */
  for (int from = 0; from < n; from += 512) {                         /* the NPU takes 512 rows at a time ... */
    const int rows = n - from < 512 ? n - from : 512;
    const int pad = rows > 128 ? (rows + 127) & ~127 : rows;          /* ... in multiples of 128 */
    const int8_t *p = v + from * kv_dim;
    uint32_t *w = (uint32_t *)w8;
    for (int t = 0; t < pad; t++, w += 2) w[0] = w[1] = t < rows ? (uint8_t)qx[from + t] * 0x01010101u : 0;
    if (!USE_NPU || npu_wsum(p, pad, hs, kv_dim, w8, acc))
      for (int c = 0; c < hs; c++) {
        acc[c] = 0;
        for (int t = 0; t < rows; t++) acc[c] += p[t * kv_dim + c] * qx[from + t];
      }
    for (int c = 0; c < hs; c++) acc[hs + c] = from ? acc[hs + c] + acc[c] : acc[c];
  }
  rescale(acc + hs, 0, hs, sw * 65536.0f, out);
}

static void add(const int32_t *d) { for (int i = 0; i < F->dim; i++) x[i] += d[i]; }

static void layer(int l, int pos, int follow) {
  const int m = l * MATS_PER_LAYER, bytes = ctx128 * kv_dim, n = pos + 1;
  int32_t *ks = kv_scale + 2 * l * F->ctx, *vs = ks + F->ctx;
  float s;
  int8_t *k = kv + 2 * l * bytes, *v = k + bytes;
  if (kv_dram) {                                                      /* bring this layer's cache on chip */
    k = kv_buf, v = k + bytes;
    for (int i = 0; i < 2 && pos; i++) {
      wait_dma();
      npu_dma_start(i ? v : k, kv_dram + (2 * l + i) * bytes, (uint32_t)(pos * kv_dim + 3) & ~3u);
    }
    wait_dma();
  }
  /* attention */
  s = norm(x, 2 * l, F->dim, qx);
  apply(m + Q, m + K, qx, s, to_q16, t2);
  apply(m + K, m + V, qx, s, to_q16, t1);
  rotate(t1, kv_dim, pos);
  ks[pos] = (int32_t)(quantize(t1, kv_dim, k + pos * kv_dim) * 2048.0f);   /* scales < 16 */
  apply(m + V, m + O, qx, s, to_q16, t1);
  vs[pos] = (int32_t)(quantize(t1, kv_dim, v + pos * kv_dim) * 2048.0f);
  if (kv_dram) {
    memcpy(kv_dram + 2 * l * bytes + pos * kv_dim, k + pos * kv_dim, (uint32_t)kv_dim);
    memcpy(kv_dram + (2 * l + 1) * bytes + pos * kv_dim, v + pos * kv_dim, (uint32_t)kv_dim);
  }
  rotate(t2, F->dim, pos);
  int8_t *qq = (int8_t *)t1;                                          /* quantised query, all heads */
  s = quantize(t2, F->dim, qq) * 16.0f / sqrtf((float)hs);
  for (int h = 0; h < F->heads; h++) {
    const int g = h * F->kv_heads / F->heads * hs;
    head(qq + h * hs, s, k + g, v + g, ks, n, t2 + h * hs);
  }
  s = quantize(t2, F->dim, qx) / 65536.0f;
  apply(m + O, m + W1, qx, s, to_q16, t1);
  add(t1);
  /* feed forward: W2 * (SiLU(W1 * x) * (W3 * x)) */
  s = norm(x, 2 * l + 1, F->dim, qx);
  apply(m + W1, m + W3, qx, s, to_q16, t1);
  apply(m + W3, m + W2, qx, s, to_q16, t2);
  const int32_t *table = (const int32_t *)(base + F->silu);
  for (int i = 0; i < F->hidden; i++) {
    int32_t a = t1[i];
    const uint32_t u = (uint32_t)(a + (8 << 16));
    if (u < 16u << 16) {
      const int32_t *p = table + (u >> 11);
      a = p[0] + (((p[1] - p[0]) * (int32_t)(u & 2047)) >> 11);
    } else if (a < 0) a = 0;
    t1[i] = (int32_t)(((int64_t)a * t2[i]) >> 16);
  }
  s = quantize(t1, F->hidden, qx) / 65536.0f;
  apply(m + W2, follow, qx, s, to_q16, t1);
  add(t1);
}

int llm_step(llm_t *m, int token, int pos, int want) {
  const int cls = F->layers * MATS_PER_LAYER;
  const mat_t *e = mats + F->n_mats - 1;                              /* embedding: the last matrix */
  const int8_t *row = (const int8_t *)base + e->w + token * e->stride;
  const int32_t mant = ((const int32_t *)(base + e->mant))[token];
  wait_cycles = 0;
  for (int i = 0; i < F->dim; i++) acc[i] = row[i];
  rescale(acc, 0, F->dim, ldexpf((float)mant, e->exp - 31 + 16), x);
  for (int l = 0; l < F->layers; l++)
    layer(l, pos, l + 1 < F->layers ? (l + 1) * MATS_PER_LAYER : want ? cls : 0);
  best = INT32_MIN, best_at = -1, hash = 0;
  if (want) {
    const float s = norm(x, 2 * F->layers, F->dim, qx);
    apply(cls, 0, qx, s, to_argmax, t1);
  }
  m->hash = hash;
  m->wait_cycles = wait_cycles;
  return best_at;
}

const char *llm_piece(const llm_t *m, int token, int *len) {
  const uint32_t *at = (const uint32_t *)(base + m->f->piece_at) + token;
  *len = (int)(at[1] - at[0]);
  return (const char *)base + m->f->pieces + at[0];
}

/* ---- memory */
static uint8_t *pool, *pool_end;
static void *grab(uint32_t n) {
  uint8_t *p = pool;
  n = (n + 7) & ~7u;
  if ((uint32_t)(pool_end - pool) < n) return pool_end = pool, (void *)0;
  pool += n;
  return p;
}

int llm_init(llm_t *m, const void *file, uint8_t *fast, uint32_t fast_bytes, uint8_t *slow, uint32_t slow_bytes) {
  F = file, base = file;
  if (F->magic != 0x314D4C54) return -1;
  mats = (const mat_t *)(base + F->mats);
  hs = F->dim / F->heads, kv_dim = hs * F->kv_heads;
  const int big = F->hidden > F->dim ? F->hidden : F->dim, rows = big > 2 * MAX_ROWS ? big : 2 * MAX_ROWS;
  if (F->ctx > 1024 || F->dim > 4096 || F->hidden > 4096 || hs % 8) return -1;
  pool = (uint8_t *)(((uintptr_t)fast + 7) & ~(uintptr_t)7), pool_end = fast + fast_bytes;
  x = grab(4u * (uint32_t)F->dim), acc = grab(4u * (uint32_t)rows);
  t0 = grab(4u * (uint32_t)rows), t1 = grab(4u * (uint32_t)rows), t2 = grab(4u * (uint32_t)rows);
  qx = grab((uint32_t)rows), w8 = grab(8 * 512);
  kv_scale = grab(8u * (uint32_t)(F->layers * F->ctx));
  block[0] = block[1] = 0;
  next.mat = -1;
  if (USE_NPU && !on_chip(base)) {
    block[0] = grab(BLOCK);
    if (block[0] && !npu_dma_start(block[0], base, 8)) block[1] = grab(BLOCK);
  }
  if (pool_end == pool) return -1;
  /* the cache for all layers on chip if it fits, else one layer on chip and the rest in SDRAM */
  const uint32_t per_layer = 2u * (uint32_t)kv_dim, left = (uint32_t)(pool_end - pool);
  int c = F->ctx;
  kv_dram = 0;
  ctx128 = (c + 127) & ~127;
  if (per_layer * (uint32_t)(ctx128 * F->layers) > left && slow && per_layer * (uint32_t)ctx128 <= left &&
      per_layer * (uint32_t)(ctx128 * F->layers) <= slow_bytes) {
    kv_dram = (int8_t *)slow, kv_buf = grab(per_layer * (uint32_t)ctx128);
  } else {
    while (ctx128 && per_layer * (uint32_t)(ctx128 * F->layers) > left) ctx128 -= 128;
    if (!ctx128) return -1;
    if (c > ctx128) c = ctx128;
    kv = grab(per_layer * (uint32_t)(ctx128 * F->layers));
  }
  m->f = F, m->ctx = c, m->kv_in_dram = kv_dram != 0;
  return 0;
}
