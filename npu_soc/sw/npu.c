/* SPDX-License-Identifier: Apache-2.0 */
#include "npu.h"
#include <stddef.h>

enum { R_CTRL, R_OP, R_IN, R_IN2, R_OUT, R_WGT, R_BIAS, R_MULT, R_SHIFT, R_IN_HW, R_OUT_HW, R_CH, R_KERNEL,
       R_PAD, R_ROW, R_ROWSTEP, R_COLSTEP, R_OUTPIX, R_FBYTES, R_LEN, R_OFFS, R_ACT, R_QMULT, R_QSHIFT,
       R_T1MULT, R_T2MULT, R_T1CFG, R_T2CFG, R_CYCLES };
enum { M_CONV, M_DW, M_POOL, M_ADD, M_COPY, F_BIAS_NULL = 1 << 3, F_FILL = 1 << 4, F_RAW = 1 << 16, F_ONES = 1 << 17,
       F_SHARE = 1 << 18, F_UNARY = 1 << 19, F_TABMEM = 1 << 20, F_MUL = 1 << 21, F_UNI = 1 << 22 };
enum { WBUF_WORDS = 512, MAX_OC = 512, MAX_IC = 4096, MAX_DIM = 4095 };

uint32_t npu_busy_cycles, npu_lists;

void npu_finish(void) {
  npu_wait();
  npu_busy_cycles += npu_rd(R_CYCLES);
}

static void go(void) {
  npu_wr(R_CTRL, 1);
  npu_finish();
}

static uint32_t act(int lo, int hi) { return ((uint32_t)(hi & 255) << 8) | (uint32_t)(lo & 255); }
static uint32_t offs(int in, int out) { return ((uint32_t)(out & 511) << 16) | (uint32_t)(in & 511); }
static uint32_t hw(int h, int w) { return ((uint32_t)h << 16) | (uint32_t)w; }

/* Bring bytes [src, src + n) into the staging area at offset at; returns their on-chip address. */
static int stage(const void *src, uint32_t n, uint32_t at, uint32_t *addr) {
  const uint32_t skew = (uint32_t)((uintptr_t)src & 3);
  if (npu_dma_start(npu_stage + at, (const uint8_t *)src - skew, (n + skew + 3) & ~3u)) return -1;
  npu_dma_wait();
  if (npu_addr(npu_stage + at, addr)) return -1;
  *addr += skew;
  return 0;
}

/* ---- external tensors ---- */
static struct { int8_t *p; uint32_t size, used; } work;

void npu_set_work(void *p, uint32_t bytes) { work.p = (int8_t *)p, work.size = bytes, work.used = 0; }
uint32_t npu_work_mark(void) { return work.used; }
void npu_work_release(uint32_t mark) { work.used = mark; }
uint32_t npu_work_left(void) { return work.size > work.used + 32 ? work.size - work.used - 32 : 0; }
int npu_is_ext(const void *p) { uint32_t a; return npu_addr(p, &a) != 0; }

/* n bytes of the work area with the same address modulo 4 as `like`, as the DMA copies whole words */
static int8_t *work_buf(const void *like, uint32_t n) {
  const uint32_t at = ((work.used + 7) & ~7u) + ((uint32_t)(uintptr_t)like & 3);
  if (at + n + 4 > work.size) return 0;
  work.used = at + n + 3;
  return work.p + at;
}

/* ext -> chip, where the words around the chip buffer may be overwritten (work and staging buffers) */
static int load(int8_t *chip, const int8_t *ext, uint32_t n) {
  const uint32_t skew = (uint32_t)(uintptr_t)ext & 3;
  if (npu_dma_start(chip - skew, ext - skew, (n + skew + 3) & ~3u)) return -1;
  npu_dma_wait();
  return 0;
}

/* Exact copy in either direction between addresses that agree modulo 4: odd bytes by the CPU, the rest by DMA. */
static int transfer(int8_t *dst, const int8_t *src, uint32_t n, int to_ext) {
  uint32_t words;
  for (; n && ((uintptr_t)dst & 3); n--) *dst++ = *src++;
  words = n & ~3u;
  if (words) {
    if (to_ext ? npu_dma_store(dst, src, words) : npu_dma_start(dst, src, words)) return -1;
    npu_dma_wait();
  }
  for (uint32_t i = words; i < n; i++) dst[i] = src[i];
  return 0;
}

const int8_t *npu_view(const int8_t *p, uint32_t n) {
  int8_t *v;
  if (!npu_is_ext(p)) return p;
  return (v = work_buf(p, n)) && !load(v, p, n) ? v : 0;
}
int8_t *npu_view_out(int8_t *p, uint32_t n) { return npu_is_ext(p) ? work_buf(p, n) : p; }
int8_t *npu_work_alloc(uint32_t n) { return work_buf(0, n); }
int npu_view_store(int8_t *p, const int8_t *view, uint32_t n) { return p == view ? 0 : transfer(p, view, n, 1); }

const int8_t *npu_stage_in(const void *src, uint32_t n, uint32_t at) {
  uint32_t a, base;
  return stage(src, n, at, &a) || npu_addr(npu_stage, &base) ? 0 : (const int8_t *)npu_stage + (a - base);
}

static int staged;            /* the constants of this convolution are already in the staging area, from its previous part */

static int window_op(const npu_conv_t *c, int mode, uint32_t flags) {
  uint32_t in, out, w = 0, bias = 0, mult = 0, shift = 0, ba0;
  const int ones = (flags & F_ONES) != 0, osz = flags & F_RAW ? 4 : 1;
  const int kw = c->k_h * c->k_w * (mode == M_CONV ? (c->in_c + 7) / 8 : 1);   /* weight words per group */
  const int fbytes = c->k_h * c->k_w * c->in_c;
  int groups = mode == M_POOL || ones ? MAX_OC / 8 : kw > WBUF_WORDS ? 0 : flags & F_SHARE ? MAX_OC / 8 : WBUF_WORDS / kw;
  int step, ext_w = 0, ext_b = 0;
  if (groups > MAX_OC / 8) groups = MAX_OC / 8;
  step = groups * 8;
  if (!step || c->in_c > MAX_IC || c->in_h > MAX_DIM || c->in_w > MAX_DIM || c->out_h > MAX_DIM ||
      c->out_w > MAX_DIM || c->k_h > 255 || c->k_w > 255 || c->s_h > 255 || c->s_w > 255 || c->pad_t > 255 ||
      c->pad_l > 255 || c->pad_t < 0 || c->pad_l < 0)
    return -1;
  if (mode != M_CONV && c->in_c < c->out_c) return -1;
  if (npu_addr(c->in, &in) || npu_addr(c->out, &out)) return -1;
  if (mode != M_POOL) {
    if (!ones && npu_addr(c->weights, &w)) {
      ext_w = 1;
      if (mode == M_CONV) {                                              /* filters are contiguous: go chunk by chunk */
        if (step * fbytes > NPU_STAGE_BYTES) step = NPU_STAGE_BYTES / fbytes & ~7;
        if (!step) return -1;
      } else if (fbytes > NPU_STAGE_BYTES) return -1;
    }
    if (c->bias && npu_addr(c->bias, &bias)) ext_b = 1;
    if (staged && (step < c->out_c || flags & F_ONES)) staged = 0;       /* more than one job: they overwrite each other's */
    if (staged) {
      if (npu_addr(npu_stage, &ba0)) return -1;
      if (ext_w) w = ba0 + ((uint32_t)(uintptr_t)c->weights & 3);
      if (ext_b) bias = ba0 + NPU_STAGE_BYTES + 32 + ((uint32_t)(uintptr_t)c->bias & 3);
      ext_w = ext_b = 0;
    } else if (ext_w && mode != M_CONV && stage(c->weights, (uint32_t)fbytes, 0, &w)) return -1;
    if (c->mult && !(flags & F_RAW)) {
      if (npu_addr(c->mult, &mult) || npu_addr(c->shift, &shift)) return -1;
    } else if (!(flags & F_RAW)) flags |= F_UNI;
  }
  {
    const uint32_t row = (uint32_t)(c->custom_row ? c->row_step : c->in_w * c->in_c);
    in -= (uint32_t)c->pad_t * row + (uint32_t)(c->pad_l * c->in_c);     /* address of the padded origin */
    npu_wr(R_OP, (uint32_t)mode | flags | (c->bias ? 0 : F_BIAS_NULL));
    npu_wr(R_IN_HW, hw(c->in_h, c->in_w));
    npu_wr(R_OUT_HW, hw(c->out_h, c->out_w));
    npu_wr(R_KERNEL, (uint32_t)c->k_h << 24 | (uint32_t)c->k_w << 16 | (uint32_t)c->s_h << 8 | (uint32_t)c->s_w);
    npu_wr(R_PAD, (uint32_t)c->pad_t << 8 | (uint32_t)c->pad_l);
    npu_wr(R_ROW, row);
    npu_wr(R_ROWSTEP, row * (uint32_t)c->s_h);
    npu_wr(R_COLSTEP, (uint32_t)(c->s_w * c->in_c));
    npu_wr(R_OUTPIX, (uint32_t)((c->out_step ? c->out_step : c->out_c) * osz));
    npu_wr(R_FBYTES, (uint32_t)(c->w_step ? c->w_step : fbytes));
    npu_wr(R_OFFS, mode == M_POOL || ones ? 0 : offs(c->in_off, c->out_off));
    npu_wr(R_ACT, act(c->act_min, c->act_max));
    npu_wr(R_QMULT, mode == M_POOL ? 1u << 30 : (uint32_t)c->u_mult);    /* identity for MAX_POOL */
    npu_wr(R_QSHIFT, mode == M_POOL ? 1 : (uint32_t)c->u_shift & 63);
  }
  for (int ch = 0; ch < c->out_c; ch += step) {
    const int n = c->out_c - ch < step ? c->out_c - ch : step;
    const uint32_t lane = mode == M_CONV ? 0 : (uint32_t)ch;
    uint32_t wa = w + (mode == M_CONV ? (uint32_t)(ch * fbytes) : flags & F_SHARE ? 0 : lane), ba = bias + 4u * (uint32_t)ch;
    if (ext_w && mode == M_CONV && stage(c->weights + ch * fbytes, (uint32_t)(n * fbytes), 0, &wa)) return -1;
    if (ext_b && stage(c->bias + ch, 4u * (uint32_t)n, NPU_STAGE_BYTES + 32, &ba)) return -1;
    npu_wr(R_CH, hw(c->in_c, n));
    npu_wr(R_IN, in + lane);
    npu_wr(R_OUT, out + (uint32_t)(ch * osz));
    npu_wr(R_WGT, wa);
    npu_wr(R_BIAS, ba);
    npu_wr(R_MULT, mult + 4u * (uint32_t)ch);
    npu_wr(R_SHIFT, shift + 4u * (uint32_t)ch);
    go();
  }
  return 0;
}

/* A filter that does not fit the weight buffer (3 x 3 x 512 in ResNets): convolve with some kernel rows at a time, add
 * the INT32 results up and requantise them here. For small feature maps, which is where such filters occur. */
static int conv_split(const npu_conv_t *c) {
  static int32_t acc[2][1024];
  const int row = c->custom_row ? c->row_step : c->in_w * c->in_c, wrow = c->k_w * c->in_c, fbytes = c->k_h * wrow;
  const int pixel = c->out_step ? c->out_step : c->out_c;
  const int rows = WBUF_WORDS / (c->k_w * ((c->in_c + 7) / 8)), oh = 1024 / 8 / c->out_w;
  uint32_t w = 0;
  const int ext = npu_addr(c->weights, &w), step = ext && fbytes * 8 > NPU_STAGE_BYTES ? NPU_STAGE_BYTES / fbytes : 8;
  npu_conv_t p = *c;
  if (!rows || !oh || !step || c->w_step) return -1;
  p.bias = 0, p.out_off = 0, p.w_step = fbytes, p.out_step = 0;
  for (int ch = 0; ch < c->out_c; ch += step) {
    const int n = c->out_c - ch < step ? c->out_c - ch : step;
    const int8_t *weights = c->weights + ch * fbytes;
    if (ext) {
      if (!(weights = npu_stage_in(weights, (uint32_t)(n * fbytes), 0))) return -1;
    }
    p.out_c = n;
    for (int y = 0; y < c->out_h; y += oh) {
      const int count = (p.out_h = c->out_h - y < oh ? c->out_h - y : oh) * c->out_w * n;
      for (int k = 0; k < c->k_h; k += rows) {
        const int top = y * c->s_h - c->pad_t + k, skip = top > 0 ? top : 0;   /* input row under kernel row k */
        int32_t *a = acc[k > 0];
        p.k_h = c->k_h - k < rows ? c->k_h - k : rows;
        p.pad_t = skip - top, p.in = c->in + skip * row, p.in_h = c->in_h - skip;
        p.weights = weights + k * wrow, p.out = (int8_t *)a;
        if (p.in_h <= 0) for (int i = 0; i < count; i++) a[i] = 0;             /* padding only */
        else if (window_op(&p, M_CONV, F_RAW)) return -1;
        if (k) for (int i = 0; i < count; i++) acc[0][i] += a[i];
      }
      for (int i = 0; i < count; i += n)
        for (int j = 0; j < n; j++) {
          const int right = 31 - (c->mult ? c->shift[ch + j] : c->u_shift);
          const int64_t v = (int64_t)(acc[0][i + j] + (c->bias ? c->bias[ch + j] : 0)) * (c->mult ? c->mult[ch + j] : c->u_mult);
          const int32_t r = (int32_t)((v + ((int64_t)1 << (right - 1))) >> right) + c->out_off;
          c->out[(y * c->out_w + i / n) * pixel + ch + j] = (int8_t)(r < c->act_min ? c->act_min : r > c->act_max ? c->act_max : r);
        }
    }
  }
  return 0;
}

static int window_job(const npu_conv_t *c, int mode, uint32_t flags) {
  const int big = mode == M_CONV && !(flags & F_RAW) && c->k_h * c->k_w * ((c->in_c + 7) / 8) > WBUF_WORDS;
  return big ? conv_split(c) : window_op(c, mode, flags);
}

/* Window operation on tensors that may be external: as many output rows at a time as the work area can hold. */
static int window(const npu_conv_t *c, int mode, uint32_t flags) {
  const int ext_in = npu_is_ext(c->in), ext_out = npu_is_ext(c->out);
  const uint32_t mark = work.used;
  npu_conv_t p = *c;
  uint32_t in_row, out_row, fixed, per_row, left;
  int rows, rc = -1;
  if (!ext_in && !ext_out) return window_job(c, mode, flags);
  if (!work.size || c->custom_row || c->out_step || c->w_step) return -1;
  if (c->in_h == 1 && c->k_h == 1 && c->k_w == 1 && c->s_w == 1 && !c->pad_l && !c->pad_t && c->in_w == c->out_w)
    p.in_h = p.out_h = c->in_w, p.in_w = p.out_w = 1;                    /* one long row: treat its pixels as rows */
  in_row = (uint32_t)(p.in_w * p.in_c), out_row = (uint32_t)(p.out_w * p.out_c) * (flags & F_RAW ? 4 : 1);
  if (mode == M_CONV && !(flags & F_RAW)) {                              /* large weights: once to the chip, not for every part */
    const uint32_t n = (uint32_t)(c->k_h * c->k_w * c->in_c * c->out_c);
    if (n > NPU_STAGE_BYTES && npu_is_ext(c->weights) && n < npu_work_left() / 2 && !(p.weights = npu_view(c->weights, n))) goto end;
  }
  fixed = ext_in && p.k_h > p.s_h ? (uint32_t)(p.k_h - p.s_h) * in_row : 0;
  per_row = (ext_in ? (uint32_t)p.s_h * in_row : 0) + (ext_out ? out_row : 0);
  left = npu_work_left();
  if (left < fixed + 32) goto end;
  rows = (int)((left - fixed - 32) / per_row);
  if (rows > p.out_h) rows = p.out_h;
  if (rows < 1) goto end;
  {
    const npu_conv_t all = p;
    const uint32_t mark2 = work.used;
    for (int y = 0; y < all.out_h; y += rows) {
      const int n = all.out_h - y < rows ? all.out_h - y : rows, top = y * all.s_h - all.pad_t;
      const int from = top > 0 ? top : 0, end = top + (n - 1) * all.s_h + all.k_h, to = end < all.in_h ? end : all.in_h;
      int8_t *out = all.out + (uint32_t)y * out_row;
      if (to <= from) goto end;
      p.in = npu_view(all.in + (uint32_t)from * in_row, (uint32_t)(to - from) * in_row);
      p.out = npu_view_out(out, (uint32_t)n * out_row);
      if (!p.in || !p.out) goto end;
      p.pad_t = from - top, p.in_h = to - from, p.out_h = n;
      staged = y > 0;
      if (window_job(&p, mode, flags) || npu_view_store(out, p.out, (uint32_t)n * out_row)) goto end;
      work.used = mark2;
    }
  }
  rc = 0;
end:
  staged = 0;
  work.used = mark;
  return rc;
}

static int plain(const npu_conv_t *c) { return c->dil_h <= 1 && c->dil_w <= 1 && !c->up_h && !c->up_w && !c->ring; }       /* the rest needs npu_cop */
int npu_conv(const npu_conv_t *c) { return plain(c) ? window(c, M_CONV, 0) : -1; }
int npu_dwconv(const npu_conv_t *c) { return plain(c) && c->in_c == c->out_c ? window(c, M_DW, 0) : -1; }
int npu_pin(const void *p, uint32_t n) { (void)p, (void)n; return -1; }
int npu_dwshare(const npu_conv_t *c) { return c->in_c == c->out_c ? window(c, M_DW, F_SHARE) : -1; }
int npu_maxpool(const npu_conv_t *c) { return c->in_c == c->out_c ? window(c, M_POOL, 0) : -1; }
int npu_avgpool(const npu_conv_t *c) { return c->in_c == c->out_c ? window(c, M_DW, F_ONES) : -1; }

int npu_sumpool(const npu_conv_t *c, int32_t *sums) {
  npu_conv_t t = *c;
  const uint32_t mark = work.used, row = (uint32_t)(c->in_w * c->in_c), sum = 4u * (uint32_t)c->out_c;
  int32_t *part;
  int rows, rc = 0;
  t.out = (int8_t *)sums;
  t.bias = 0;
  if (!window(&t, M_DW, F_ONES | F_RAW)) return 0;
  /* a window larger than the work area, for global pooling: add up the sums of some rows at a time */
  if (!work.size || !npu_is_ext(c->in) || c->out_h * c->out_w != 1 || c->pad_t || c->pad_l || c->k_h > c->in_h) return -1;
  part = (int32_t *)work_buf(sums, sum);
  rows = part && npu_work_left() > row ? (int)(npu_work_left() / row) : 0;
  if (!rows) rc = -1;
  for (int y = 0; !rc && y < c->k_h; y += rows) {
    t.k_h = t.in_h = c->k_h - y < rows ? c->k_h - y : rows;
    t.in = c->in + (uint32_t)y * row, t.out = (int8_t *)(y ? part : sums);
    rc = window(&t, M_DW, F_ONES | F_RAW);
    for (int i = 0; y && i < c->out_c; i++) sums[i] += part[i];
  }
  work.used = mark;
  return rc;
}

int npu_rowsum(const int8_t *in, int rows, int cols, int32_t *sums) {
  static int8_t ones[1024];
  npu_conv_t c = {0};
  if (cols > (int)sizeof ones) return -1;
  for (int i = 0; i < cols && !ones[cols - 1]; i++) ones[i] = 1;
  c.in = in, c.weights = ones, c.out = (int8_t *)sums;
  c.in_w = c.out_w = rows, c.in_c = cols;
  c.in_h = c.out_h = c.out_c = c.k_h = c.k_w = c.s_h = c.s_w = 1;
  return window(&c, M_CONV, F_RAW);
}

int npu_matvec_rows(int cols) {
  const int n = WBUF_WORDS / ((cols + 7) / 8) * 8;
  return n < MAX_OC ? n : MAX_OC;
}

int npu_matvec_start(const int8_t *x, const int8_t *w, int rows, int cols, int stride, int32_t *out) {
  uint32_t px, pw, po;
  if (rows > npu_matvec_rows(cols) || npu_addr(x, &px) || npu_addr(w, &pw) || npu_addr(out, &po)) return -1;
  npu_wr(R_OP, (uint32_t)M_CONV | F_RAW | F_BIAS_NULL);
  npu_wr(R_IN_HW, hw(1, 1));
  npu_wr(R_OUT_HW, hw(1, 1));
  npu_wr(R_KERNEL, 0x01010101);
  npu_wr(R_PAD, 0);
  npu_wr(R_FBYTES, (uint32_t)stride);
  npu_wr(R_OFFS, 0);
  npu_wr(R_IN, px);
  npu_wr(R_CH, hw(cols, rows));
  npu_wr(R_OUT, po);
  npu_wr(R_WGT, pw);
  npu_wr(R_CTRL, 1);
  return 0;
}

int npu_matvec(const int8_t *x, const int8_t *w, int rows, int cols, int stride, int32_t *out) {
  const int step = npu_matvec_rows(cols);
  if (!step) return -1;
  for (int r = 0; r < rows; r += step) {
    if (npu_matvec_start(x, w + r * stride, rows - r < step ? rows - r : step, cols, stride, out + r)) return -1;
    npu_finish();
  }
  return 0;
}

int npu_wsum(const int8_t *v, int rows, int cols, int stride, const int8_t *w8, int32_t *out) {
  static npu_conv_t c;                     /* zero except for the fields below; the value rows are the pixels of a (rows/128) x 128 image */
  c.in = v, c.weights = w8, c.out = (int8_t *)out;
  c.k_w = c.in_w = rows > 128 ? 128 : rows;
  c.k_h = c.in_h = (rows + 127) / 128;
  c.in_c = stride, c.out_c = cols;
  c.out_h = c.out_w = c.s_h = c.s_w = 1;
  return window_op(&c, M_DW, F_RAW | F_SHARE);
}

static int element_job(const npu_add_t *a, uint32_t flags, const int32_t *table) {
  uint32_t pa, pb, po, pt = 0;
  if (a->len <= 0 || npu_addr(a->a, &pa) || npu_addr(a->b, &pb) || npu_addr(a->out, &po)) return -1;
  if (table && npu_addr(table, &pt)) return -1;
  npu_wr(R_OP, M_ADD | flags);
  npu_wr(R_IN, pa);
  npu_wr(R_IN2, pb);
  npu_wr(R_OUT, po);
  npu_wr(R_WGT, pt);
  npu_wr(R_LEN, (uint32_t)a->len);
  npu_wr(R_OFFS, offs(0, a->out_off));
  npu_wr(R_ACT, act(a->act_min, a->act_max));
  npu_wr(R_QMULT, (uint32_t)a->out_mult);
  npu_wr(R_QSHIFT, (uint32_t)a->out_shift & 63);
  npu_wr(R_T1MULT, (uint32_t)a->a_mult);
  npu_wr(R_T2MULT, (uint32_t)a->b_mult);
  npu_wr(R_T1CFG, (uint32_t)a->left_shift << 24 | ((uint32_t)a->a_shift & 63) << 16 | ((uint32_t)a->a_off & 511));
  npu_wr(R_T2CFG, ((uint32_t)a->b_shift & 63) << 16 | ((uint32_t)a->b_off & 511));
  go();
  return 0;
}

static int in_stage(const void *p) { return (const uint8_t *)p >= npu_stage && (const uint8_t *)p < npu_stage + NPU_STAGE_BYTES; }

/* Without a work area the staging area serves for external operands, unless the caller uses it for something else. */
static int borrow_stage(const void *a, const void *b, const void *c) {
  if (work.size || in_stage(a) || in_stage(b) || in_stage(c) || npu_is_ext(npu_stage)) return 0;
  npu_set_work(npu_stage, NPU_STAGE_BYTES);
  return 1;
}

static int elementwise(const npu_add_t *a, uint32_t flags, const int32_t *table) {
  const int ext_a = npu_is_ext(a->a), unary = (flags & F_UNARY) != 0, ext_b = !unary && npu_is_ext(a->b), ext_out = npu_is_ext(a->out);
  const uint32_t mark = work.used;
  const int n = ext_a + ext_b + ext_out, borrowed = n ? borrow_stage(a->a, a->b, a->out) : 0;
  npu_add_t t = *a;
  int part, rc = -1;
  if (!n) return element_job(a, flags, table);
  part = ((int)npu_work_left() / n - 16) & ~7;
  if (part >= 64) rc = 0;
  for (int i = 0; !rc && i < a->len; i += part) {
    t.len = a->len - i < part ? a->len - i : part;
    t.a = npu_view(a->a + i, (uint32_t)t.len);
    t.b = unary ? t.a : npu_view(a->b + i, (uint32_t)t.len);
    t.out = npu_view_out(a->out + i, (uint32_t)t.len);
    if (!t.a || !t.b || !t.out || element_job(&t, flags, table) || npu_view_store(a->out + i, t.out, (uint32_t)t.len)) rc = -1;
    work.used = mark;
  }
  if (borrowed) npu_set_work(0, 0);
  return rc;
}

int npu_add(const npu_add_t *a) { return elementwise(a, 0, 0); }
int npu_mul(const npu_add_t *a) { return elementwise(a, F_MUL, 0); }

int npu_prelu(const npu_add_t *a, int period, int slopes) { return (void)a, (void)period, (void)slopes, -1; }
int npu_requant(const int8_t *in, int8_t *out, int len, int in_off, int out_off, int32_t mult, int shift) {
  npu_add_t a = {in, in, out, len, in_off, 0, out_off, mult, 0, 1 << 30, shift, 0, 1, 0, -128, 127};
  return elementwise(&a, F_UNARY, 0);
}

int npu_lut(const int8_t *in, int8_t *out, int len, const int32_t table[256]) {
  npu_add_t a = {in, in, out, len, 0, 0, 0, 0, 0, 1 << 30, 0, 0, 1, 0, -128, 127};
  return elementwise(&a, F_UNARY | F_TABMEM, table);
}

static int block_op(uint32_t op, uint32_t src, int8_t *dst, int len, int n, int src_step, int dst_step) {
  uint32_t po;
  if (len <= 0 || n <= 0 || npu_addr(dst, &po)) return -1;
  npu_wr(R_OP, op);
  npu_wr(R_LEN, (uint32_t)len);
  npu_wr(R_COLSTEP, (uint32_t)src_step);
  npu_wr(R_OUTPIX, (uint32_t)dst_step);
  while (n > 0) {
    const int m = n < MAX_DIM ? n : MAX_DIM;
    npu_wr(R_OUT_HW, hw(1, m));
    npu_wr(R_IN, src);
    npu_wr(R_OUT, po);
    go();
    src += (uint32_t)(m * src_step);
    po += (uint32_t)(m * dst_step);
    n -= m;
  }
  return 0;
}

/* One block between any two places. */
static int move(const int8_t *in, int8_t *out, uint32_t len) {
  const int ext_in = npu_is_ext(in), ext_out = npu_is_ext(out), same = !(((uintptr_t)in ^ (uintptr_t)out) & 3);
  const uint32_t mark = work.used;
  uint32_t part;
  if (ext_in != ext_out && same) return transfer(out, in, len, ext_out);
  part = (npu_work_left() / 2 - 16) & ~7u;                               /* through the work area, shifted if necessary */
  if (npu_work_left() < 256) return -1;
  for (uint32_t i = 0; i < len; i += part) {
    const uint32_t n = len - i < part ? len - i : part;
    const int8_t *a = npu_view(in + i, n);
    int8_t *b = !a ? 0 : same ? (int8_t *)(uintptr_t)a : npu_view_out(out + i, n);
    uint32_t pa;
    const int bad = !b || (!same && (npu_addr(a, &pa) || block_op(M_COPY, pa, b, (int)n, 1, 0, 0))) || npu_view_store(out + i, b, n);
    work.used = mark;
    if (bad) return -1;
  }
  return 0;
}

/* Blocks at a stride, at least one side external: whole spans go through the work area. */
static int copy_ext(const int8_t *in, int8_t *out, int len, int n, int src_step, int dst_step, int fill, uint32_t op) {
  const int ext_in = !fill && npu_is_ext(in), ext_out = npu_is_ext(out);
  const uint32_t mark = work.used;
  const int step = (ext_in ? src_step : 0) + (ext_out ? dst_step : 0), room = (int)npu_work_left() - 64;
  int m;
  if (src_step < 0 || dst_step < 0) return -1;
  if (step > 128 + 8 * len) {                                            /* mostly gaps: byte by byte is cheaper */
    for (int i = 0; i < n; i++, in += src_step, out += dst_step)
      for (int k = 0; k < len; k++) out[k] = fill ? *in : in[k];
    return 0;
  }
  m = (room - (ext_in + ext_out) * len) / (step ? step : 1) + 1;
  if (room < (ext_in + ext_out) * len) return -1;
  if (m > n) m = n;
  for (int i = 0; i < n; i += m) {
    const int k = n - i < m ? n - i : m;
    const uint32_t from = (uint32_t)((k - 1) * src_step + len), to = (uint32_t)((k - 1) * dst_step + len);
    int8_t *o = out + i * dst_step;
    const int8_t *a = fill ? in : npu_view(in + i * src_step, from);
    int8_t *b = ext_out && dst_step > len ? (int8_t *)(uintptr_t)npu_view(o, to) : npu_view_out(o, to);   /* keep what is in the gaps */
    uint32_t pa = 0;
    const int bad = !a || !b || (!fill && npu_addr(a, &pa)) || block_op(op, pa, b, len, k, src_step, dst_step) || npu_view_store(o, b, to);
    work.used = mark;
    if (bad) return -1;
  }
  return 0;
}

static int any_ext(const int8_t *in, int8_t *out, int len, int n, int src_step, int dst_step, int fill, uint32_t op) {
  const int borrowed = borrow_stage(in, out, out);
  int rc;
  if (len <= 0 || n <= 0) rc = -1;
  else if (!fill && (n == 1 || (src_step == len && dst_step == len))) rc = move(in, out, (uint32_t)len * (uint32_t)n);
  else if (!work.size) rc = -1;
  else {
    const int part = ((int)npu_work_left() / 2 - 64) & ~7;
    rc = 0;
    if (fill && (n == 1 || dst_step == len)) {                                     /* one long block to fill */
      const int all = len * n, k = part > 0 ? part : 1;
      for (int i = 0; !rc && i < all; i += k) rc = copy_ext(in, out + i, all - i < k ? all - i : k, 1, 0, 0, fill, op);
    } else rc = copy_ext(in, out, len, n, src_step, dst_step, fill, op);
  }
  if (borrowed) npu_set_work(0, 0);
  return rc;
}

int npu_copy(const int8_t *in, int8_t *out, int len, int n, int src_step, int dst_step) {
  uint32_t pi;
  if (npu_is_ext(out) || npu_addr(in, &pi)) return any_ext(in, out, len, n, src_step, dst_step, 0, M_COPY);
  return block_op(M_COPY, pi, out, len, n, src_step, dst_step);
}

int npu_fill(int8_t *out, int8_t value, int len, int n, int dst_step) {
  const uint32_t op = M_COPY | F_FILL | (uint32_t)(uint8_t)value << 8;
  if (npu_is_ext(out)) return any_ext(&value, out, len, n, 0, dst_step, 1, op);
  return block_op(op, 0, out, len, n, 0, dst_step);
}

int npu_fuse(int on) { (void)on; return 0; }
int npu_sync(void) { return 0; }
int npu_batch(int on) { (void)on; return 0; }
int npu_error(void) { return 0; }
int npu_recover(void) { return 0; }
void npu_dead(const void *p, uint32_t n) { (void)p, (void)n; }
int npu_widen(const int8_t *in, int8_t *out, int n, int ic, int oc, int value) { (void)in, (void)out, (void)n, (void)ic, (void)oc, (void)value; return -1; }
int npu_enlarge(const int8_t *in, int8_t *out, int h, int w, int ch, int sy, int sx, int half) { (void)in, (void)out, (void)h, (void)w, (void)ch, (void)sy, (void)sx, (void)half; return -1; }
void npu_replay(uint64_t *memory, uint32_t n) { (void)memory, (void)n; }
