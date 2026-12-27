/* SPDX-License-Identifier: Apache-2.0 */
#include "npu_cop.h"
#include <stddef.h>

/* job registers and modes, as in npu.c */
enum { R_CTRL, R_OP, R_IN, R_IN2, R_OUT, R_WGT, R_BIAS, R_MULT, R_SHIFT, R_IN_HW, R_OUT_HW, R_CH, R_KERNEL,
       R_PAD, R_ROW, R_ROWSTEP, R_COLSTEP, R_OUTPIX, R_FBYTES, R_LEN, R_OFFS, R_ACT, R_QMULT, R_QSHIFT,
       R_T1MULT, R_T2MULT, R_T1CFG, R_T2CFG, R_DIL, R_KSTEP, R_OUTROW };
enum { M_CONV, M_DW, M_POOL, M_ADD, M_COPY, F_BIAS_NULL = 1 << 3, F_FILL = 1 << 4, F_RAW = 1 << 16, F_ONES = 1 << 17,
       F_SHARE = 1 << 18, F_UNARY = 1 << 19, F_TABMEM = 1 << 20, F_MUL = 1 << 21, F_UNI = 1 << 22,
       F_KEEP = 1 << 23,                                 /* weights, parameters and tables of the engine's previous job */
       F_WHOLE = 1 << 24,                                /* the weights need more than half of the weight buffer */
       F_PLAIN = 1 << 25,                                /* depthwise without the engine's memory of earlier pixels */
       F_PRELU = 1 << 26,                              /* with F_MUL: values >= 0 are not multiplied and have the scale of table 1 */
       F_WRAP = 1 << 27 };                               /* element-wise: the second operand repeats after R_ROWSTEP bytes, a multiple of the array side */
enum { MAX_OC = 512, MAX_IC = 4096, MAX_DIM = 4095, MAX_CORES = 8, DW_W = 8, DW_H = 32 };       /* DW_*: kernels with pixel reuse */
#define NONE (~0u)
#define AL8(x) (((x) + 7) & ~7u)
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

/* How much of the local buffer an operator uses. The random tests change these, so that small tensors are also processed in many parts. */
#ifdef COP_TEST
uint32_t cop_local = 1u << 30, cop_part = 16384, cop_side = 65536;
#else
enum { cop_local = 1 << 30, cop_part = 16384, cop_side = 65536 };
#endif

static struct { uint32_t n, cores, all, local, bank, words, most, bus; } hw_;
/* array side, engines, their mask, bytes of local buffer and of one of its banks, words of the weight buffer, largest filter group, AXI bytes */
static void use_local(uint32_t bytes) {
  hw_.local = bytes, hw_.most = MIN(hw_.words, bytes / (4 * hw_.n * hw_.n));   /* two such groups may take half the local buffer */
}

/* ---- the driver's own data that the NPU reads or writes ---- */
enum { SUMS = 4096 };
static uint64_t list[COP_LIST_WORDS] NPU_DMA __attribute__((aligned(64)));
static int8_t line_[256][64] NPU_DMA __attribute__((aligned(64)));           /* 64 bytes of each value */
static int32_t sum_rows[2][SUMS] NPU_DMA __attribute__((aligned(64)));
static int8_t ones_[1024] NPU_DMA __attribute__((aligned(64)));
static int mapped(const void *p) { uint32_t r; uint64_t o; return !cop_map(p, &r, &o); }
static int fuse_mapped(void);                            /* npu_fuse.h */

static int probe(void) {                                 /* 0: there is no NPU that this driver can use */
  static int state;
  if (!state) {
    const uint32_t id = cop_read(COP_ID), a = cop_read(COP_CONFIG), b = cop_read(COP_CONFIG2), n = a >> 24, cores = b & 255, banks = b >> 24;
    state = -1;
    if (id != COP_MAGIC || cop_read(COP_VERSION) >> 16 != COP_INTERFACE || !n || !cores || cores > MAX_CORES || !banks || !(a & 0xffff)) return 0;
    if (!mapped(list) || !mapped(line_) || !mapped(sum_rows) || !mapped(ones_) || !fuse_mapped()) return 0;
    hw_.n = n, hw_.words = 1u << (a >> 16 & 255), hw_.cores = cores, hw_.all = (1u << cores) - 1, hw_.bus = b >> 16 & 255, state = 1;
    use_local((a & 0xffff) * 1024), hw_.bank = hw_.local / banks;
  }
  return state > 0;
}
int cop_ready(void) { return probe(); }

uint32_t npu_busy_cycles, npu_lists;

/* ---- command list ---- */
static uint32_t words, known[MAX_CORES], held[MAX_CORES][32];            /* registers whose value this list has already set */
static int failed, batching, dry;                        /* failed: a list ended with an error, until npu_recover(); dry: only say whether an operator is possible */

/* Command lists of npu_fuse.h that npu_replay() keeps: entries of KEPT_HEAD words (2 of signature, words of the entry, lists), then for every list 8 words, the first one its
 * length, and the list. Entries and lists begin at multiples of 64 bytes. */
enum { KEPT_HEAD = 8 };
enum { KEEP_OFF, KEEP_ON, KEEP_FULL, KEEP_NOT };         /* the lists of this run are being copied to `at`; no room for them; the host takes part, so lists are not enough */
static struct kept { uint64_t *p; uint32_t size, used, at; int state; } kept_;
static void put(uint64_t w) { list[words++] = w; }
static void keep_list(void) {
  const uint32_t n = 8 + (words + 7 & ~7u);
  if (kept_.at + n > kept_.size) { kept_.state = KEEP_FULL; return; }
  kept_.p[kept_.at] = words;
  for (uint32_t i = 0; i < words; i++) kept_.p[kept_.at + 8 + i] = list[i];
  kept_.at += n, kept_.p[kept_.used + 3]++;
}
static void flush(void) {
  uint32_t cycles = 0;
  if (words && !failed) {                                /* after an error the rest would work with wrong data */
    put((uint64_t)COP_END << 56);
    if (kept_.state == KEEP_ON) keep_list();
    if (cop_run(list, words, &cycles)) failed = 1;
    npu_busy_cycles += cycles, npu_lists++;
  }
  words = 0;
  for (int i = 0; i < MAX_CORES; i++) known[i] = 0;
}
static int send_kept(const uint64_t *p, int quiet) {     /* the lists of an entry; quiet: the caller looks after the caches */
  const uint64_t *l = p + KEPT_HEAD;
  for (uint32_t i = 0; i < p[3] && !failed; i++) {
    uint32_t cycles = 0;
    const uint32_t n = (uint32_t)l[0];
    if (quiet ? cop_send(l + 8, n, &cycles) : cop_run(l + 8, n, &cycles)) failed = 1;
    npu_busy_cycles += cycles, npu_lists++, l += 8 + (n + 7 & ~7u);
  }
  return failed ? -1 : 0;
}
static void room(uint32_t n) { if (words + n >= COP_LIST_WORDS) flush(); }      /* the engines and their buffers keep their contents */
static void wait_on(uint32_t cores, uint32_t what) {
  if (words && cores) put((uint64_t)COP_WAIT << 56 | (uint64_t)cores << 40 | what);              /* after a flush nothing is running */
}
static void wait_for(uint32_t what) { wait_on(hw_.all, what); }
static void reg(uint32_t cores, uint32_t r, uint32_t v) {
  int same = r != R_CTRL;
  for (uint32_t i = 0; i < hw_.cores; i++) if (cores >> i & 1) {
    if (!(known[i] >> r & 1) || held[i][r] != v) same = 0;
    known[i] |= 1u << r, held[i][r] = v;
  }
  if (!same) put((uint64_t)COP_REG << 56 | (uint64_t)cores << 40 | (uint64_t)r << 32 | v);
}
static void begin(void) { room(160), wait_for(COP_ALL); }
static int finish(void) {
  if (batching) return 0;
  flush();
  return failed ? -1 : 0;
}
int npu_batch(int on) {
  if (on) return batching++, 0;
  if (batching) batching--;
  return finish();
}
int npu_error(void) { return failed; }

static int reach(const void *p) { return !failed && probe() && mapped(p); }       /* every operator asks this first */

/* Constants that npu_pin() has loaded into all engines, above what the operators use of the local buffers. */
static struct { const int8_t *p; uint32_t n, at; } pin_;
static uint32_t pinned(const void *q, uint32_t n) {      /* local address or NONE */
  const ptrdiff_t off = (const int8_t *)q - pin_.p;
  return off >= 0 && (uint64_t)off + n <= pin_.n ? pin_.at + (uint32_t)off : NONE;
}

/* rows blocks of len bytes, estep apart in DRAM and lstep apart in the local buffer(s); a load may go to several engines */
static void dma(int op, uint32_t cores, const void *ext, uint32_t local, uint32_t len, uint32_t rows, int32_t estep, uint32_t lstep) {
  uint32_t region = 0;
  uint64_t off = 0;
  room(4);
  if (estep == (int32_t)len && lstep == len) len *= rows, rows = 1;
  if (cop_map(ext, &region, &off)) failed = 1;           /* cannot happen: probe() and the operators have checked everything */
  put((uint64_t)op << 56 | (uint64_t)region << 52 | (off & 0xffffffffffffull));
  put((uint64_t)rows << 48 | (uint64_t)len << 24 | local);
  put((uint64_t)cores << 56 | (uint64_t)(lstep & 0xffffff) << 32 | (uint32_t)estep);
}
static void load(uint32_t cores, const void *ext, uint32_t local, uint32_t len) { dma(COP_LOAD, cores, ext, local, len, 1, 0, 0); }

/* Finished parts that are still to be written to DRAM: that happens once the engines have started on the next ones. */
static struct { int8_t *ext; uint32_t core, local, len, rows; int32_t estep; uint32_t lstep; } late[MAX_CORES];
static uint32_t n_late;
static void store_late(uint32_t started) {               /* engines that have been given a job since; the others must become idle */
  uint32_t cores = 0;
  if (!n_late) return;
  for (uint32_t i = 0; i < n_late; i++) cores |= late[i].core;
  wait_on(cores & started, COP_SLOT), wait_on(cores & ~started, COP_CORE);
  for (uint32_t i = 0; i < n_late; i++)
    for (uint32_t r = 0; r < late[i].rows; r += 65535)
      dma(COP_STORE, late[i].core, late[i].ext + (ptrdiff_t)r * late[i].estep, late[i].local + r * late[i].lstep, late[i].len,
          MIN(late[i].rows - r, 65535), late[i].estep, late[i].lstep);
  n_late = 0;
}
static void store_later(uint32_t core, int8_t *ext, uint32_t local, uint32_t len, uint32_t rows, int32_t estep, uint32_t lstep) {
  if (estep == (int32_t)len && lstep == len) len *= rows, rows = 1;
  late[n_late].core = core, late[n_late].ext = ext, late[n_late].local = local, late[n_late].len = len, late[n_late].rows = rows;
  late[n_late].estep = estep, late[n_late++].lstep = lstep;
}

/* Keep the n bytes at p in the local buffers from now on, so that operators find weights, biases, multipliers, shifts and tables there.
 * One block at a time; n = 0: none. -1: too large (a quarter of the local buffer stays free). */
static int load_pinned(void) { return begin(), load(0, pin_.p, pin_.at, pin_.n), finish(); }
int npu_pin(const void *p, uint32_t n) {
  uint32_t all;
  npu_sync();
  if (!probe()) return n ? -1 : 0;
  all = hw_.local + (pin_.n + 63 & ~63u);
  pin_.n = 0, use_local(all);
  if (!n) return 0;
  if (n > all - all / 4 || !reach(p)) return -1;
  use_local(all - (n + 63 & ~63u));
  pin_.p = (const int8_t *)p, pin_.n = n, pin_.at = hw_.local;
  return load_pinned();                                  /* if this fails, npu_recover() does it again */
}

static uint32_t act(int lo, int hi) { return ((uint32_t)(hi & 255) << 8) | (uint32_t)(lo & 255); }
static uint32_t offs(int in, int out) { return ((uint32_t)(out & 511) << 16) | (uint32_t)(in & 511); }
static uint32_t hw(int h, int w) { return ((uint32_t)h << 16) | (uint32_t)w; }

/* ---- convolution, pooling, matrix products ----
 * The output is computed in tiles of n rows, one per engine and round. If there are too few pixels per engine to be worth loading all
 * weights into each of them, the engines share the output channels instead (`by_ch`): same rows, other filters. Local buffer:
 *   bias, multipliers, shifts | weights (all, or two buffers that take turns) | one or two slots of input rows | of output rows,
 * if possible in different banks, so that DMA and engine do not wait for each other.
 * With two slots the engines work on one round while the next one's input is loaded and the previous one's output is stored;
 * the next job waits in the engine with its weights already loaded. Weights that fit the weight buffer are loaded once.
 *
 * Time series (images one pixel wide, `line`): a tile's rows are one run of bytes, so the engine may see them differently. Depthwise: time
 * runs along the engine's columns, whose pixels it keeps, and a kernel of more than 8 taps becomes rows of 8 (`flat`). Convolution: the taps
 * become input channels (`fold`). In both cases rows of padding are really there (`solid`).
 * Dilation: if a tile has fewer rows than the dilation, only the rows that its kernels touch are loaded (`gather`).
 * Transposed convolution: the output pixels with the same position modulo the stride see the same subset of the taps, in reverse order. Each
 * such phase is an ordinary convolution (`part`), whose weights the DMA picks out of the filters; output neighbours with equally many taps
 * can be computed as further filters of one part. */

typedef struct {
  int kh, kw, dy, dx;                                    /* taps; first input row and column relative to the largest part */
  int ry, rx, g, none;                                   /* position of the output pixel, neighbours as filters; no taps: bias only */
  uint32_t filters, share, fbytes, words, step, whole, at;       /* share: filters per engine; words of weight buffer per N filters; step: filters per job */
} part_t;
enum { MAX_PART = 32 };

/* A long row: treat its pixels as rows. */
static void turn(npu_conv_t *c) {
  if (c->in_h != 1 || c->out_h != 1 || c->k_h != 1 || c->pad_t || c->up_h > 1) return;
  if (c->ring) c->in += (ptrdiff_t)c->ring_at * (c->custom_row ? c->row_step : c->in_w * c->in_c), c->ring = 0;        /* its only row */
  c->in_h = c->in_w, c->out_h = c->out_w, c->k_h = c->k_w, c->s_h = c->s_w, c->pad_t = c->pad_l, c->dil_h = c->dil_w, c->up_h = c->up_w;
  c->in_w = c->out_w = c->k_w = c->s_w = c->dil_w = 1, c->pad_l = c->custom_row = 0;
  if (c->up_h) c->up_w = 1;
}

/* n bytes of the same value */
static const int8_t *constant(int8_t value) {            /* 64 of them */
  int8_t *const p = line_[(uint8_t)value];
  if (p[63] != value) for (int i = 0; i < 64; i++) p[i] = value;
  return p;
}
static void same(uint32_t cores, uint32_t at, uint32_t n, int8_t value) {
  const int8_t *const p = constant(value);
  if (n >= 64) dma(COP_LOAD, cores, p, at, 64, n / 64, 0, 64);
  if (n & 63) load(cores, p, at + (n & ~63u), n & 63);
}
/* Input rows from .. from + n; those outside the image are skipped, or filled with `pad` if solid. */
static void load_rows(const npu_conv_t *c, uint32_t cores, int from, int n, uint32_t at, uint32_t row, int32_t erow, int solid, int8_t pad) {
  for (int k; n > 0; from += k, n -= k, at += (uint32_t)k * row) {
    if (from < 0 || from >= c->in_h) {
      k = from < 0 ? MIN(n, -from) : n;
      if (solid) same(cores, at, (uint32_t)k * row, pad);
    } else {
      const int r = c->ring ? (c->ring_at + from) % c->ring : from;
      k = MIN(n, c->in_h - from);
      if (c->ring) k = MIN(k, c->ring - r);
      dma(COP_LOAD, cores, c->in + (ptrdiff_t)r * erow, at, row, erow ? (uint32_t)k : 1, erow, row);
      if (!erow) return;
    }
  }
}
/* Filters f .. f + n of a part; fh, fw: the kernel in memory */
static void load_part(const npu_conv_t *c, const part_t *p, uint32_t cores, uint32_t f, uint32_t n, uint32_t at, int fh, int fw, int line) {
  const int oc = c->out_c, ic = c->in_c;
  if (!c->up_h) { dma(COP_LOAD, cores, c->weights + (size_t)f * (c->w_step ? (uint32_t)c->w_step : p->fbytes), at, p->fbytes, n, c->w_step ? c->w_step : (int32_t)p->fbytes, p->fbytes); return; }
  if (p->none) return;
  for (int k = 0; k < p->kh * p->kw; k++) {
    const int fy = p->ry + (p->kh - 1 - k / p->kw) * c->up_h, fx = p->rx + (p->kw - 1 - k % p->kw) * c->up_w, next = line ? fw : 1;
    const int8_t *const tap = c->weights + (size_t)(fy * fw + fx) * (size_t)ic;
    if (oc == 1) dma(COP_LOAD, cores, tap + (size_t)f * (size_t)(next * ic), at + (uint32_t)(k * ic), (uint32_t)ic, n, next * ic, p->fbytes);
    else for (uint32_t i = 0, m; i < n; i += m) {
      const uint32_t g = (f + i) / (uint32_t)oc, o = (f + i) % (uint32_t)oc;
      m = MIN(n - i, (uint32_t)oc - o);
      dma(COP_LOAD, cores, tap + ((size_t)o * (size_t)(fh * fw) + g * (size_t)next) * (size_t)ic, at + i * p->fbytes + (uint32_t)(k * ic), (uint32_t)ic, m, fh * fw * ic, p->fbytes);
    }
  }
}

static int window_in(const npu_conv_t *arg, int mode, uint32_t flags, uint32_t local) {
  npu_conv_t c = *arg;
  part_t part[MAX_PART], *p;
  const int conv = mode == M_CONV, ones = (flags & F_ONES) != 0, raw = (flags & F_RAW) != 0, share = (flags & F_SHARE) != 0, up = c.up_h > 0 || c.up_w > 0;
  const int weights = mode != M_POOL && !ones, params = mode != M_POOL && !raw && c.mult;
  const uint32_t N = hw_.n, half = hw_.words / 2;
  const uint32_t osz = raw ? 4 : 1;
  struct { const int32_t *p; uint32_t at; int load; } par[3] = {{c.bias, 0, 0}, {c.mult, 0, 0}, {c.shift, 0, 0}};
  const int8_t pad = ones ? 0 : (int8_t)-c.in_off;
  uint32_t e_ic, chunk = 0, all_w = 0, row, orow, epix, pixel, psize, pbase = 0, base, wmem, free, slot, in_room, out_room, slots, at, gap, tiles, runs = 0, jobs = 0, work = 0, before = 0;
  uint32_t zeros = 0, most_g = 1, widest = 0, w_pin = NONE, fstep;
  int32_t erow;
  int n, fast, resident = 1, one, by_ch = 0, parts = 0, line, flat = 0, fold = 0, foldx = 0, solid, fh, fw, y0 = 0, x0 = 0, oh, ow, e_kh, e_kw, taps;
  if (up) c.up_h = MAX(c.up_h, 1), c.up_w = MAX(c.up_w, 1);
  turn(&c);
  c.dil_h = MAX(c.dil_h, 1), c.dil_w = MAX(c.dil_w, 1);
  fh = c.k_h, fw = c.k_w, oh = c.out_h, ow = c.out_w;
  if (oh <= 0 || ow <= 0 || c.in_h <= 0 || c.in_w <= 0 || c.pad_t < 0 || c.pad_l < 0 || c.in_c > MAX_IC || (!conv && c.in_c < c.out_c)) return -1;
  if (up) {                                              /* rows and columns of c: groups of up_h x up_w output pixels, the first and last ones may be cut */
    const int ja = c.pad_t / c.up_h, xa = c.pad_l / c.up_w;
    if (!conv || raw || c.out_step || c.w_step || c.dil_h * c.dil_w > 1 || c.s_h != 1 || c.s_w != 1) return -1;
    y0 = c.pad_t % c.up_h, x0 = c.pad_l % c.up_w;
    c.out_h = (oh - 1 + c.pad_t) / c.up_h - ja + 1, c.out_w = (ow - 1 + c.pad_l) / c.up_w - xa + 1;
    c.k_h = (fh + c.up_h - 1) / c.up_h, c.k_w = (fw + c.up_w - 1) / c.up_w;
    c.pad_t = c.k_h - 1 - ja, c.pad_l = c.k_w - 1 - xa;
    if (c.pad_t < 0 || c.pad_l < 0) return -1;
  }
  if (c.in_w > MAX_DIM || c.out_w > MAX_DIM || c.k_h > 255 || c.k_w > 255 || c.s_h > 255 || c.s_w > 255 || c.pad_t > MAX_DIM || c.pad_l > MAX_DIM ||
      (int64_t)(c.k_h - 1) * c.dil_h > MAX_DIM || (int64_t)(c.k_w - 1) * c.dil_w > MAX_DIM) return -1;
  if (!reach(c.in) || !reach(c.out) || (weights && !reach(c.weights)) || (c.bias && !reach(c.bias)) || (params && (!reach(c.mult) || !reach(c.shift)))) return -1;
  row = (uint32_t)(c.in_w * c.in_c), erow = c.custom_row ? c.row_step : (int32_t)row;
  line = c.in_w == 1 && c.out_w == 1 && c.k_w == 1 && !c.pad_l && erow == (int32_t)row && (!up || c.up_w == 1);

  /* how the engine sees the kernel */
  e_ic = (uint32_t)c.in_c, e_kh = c.k_h, e_kw = c.k_w;
  if (line && mode == M_DW && !share && (c.dil_h == 1 || c.s_h == 1)) {
    const int r = (c.k_h + DW_W - 1) / DW_W;
    if (r * c.dil_h <= DW_H && !(ones && r > 1)) flat = 1, e_kh = r, e_kw = r > 1 ? DW_W : c.k_h, zeros = (uint32_t)((e_kh * e_kw - c.k_h) * c.in_c);
  }
  if (conv && weights && !up && c.in_c % (int)N) {       /* only then are there fewer words to compute */
    if (line && c.dil_h == 1 && c.k_h > 1 && c.k_h * c.in_c <= MAX_IC) fold = 1, e_ic = (uint32_t)(c.k_h * c.in_c), e_kh = 1;
    else if (c.dil_w == 1 && c.k_w > 1 && !c.pad_l && (c.out_w - 1) * c.s_w + c.k_w <= c.in_w && c.k_w * c.in_c <= MAX_IC) foldx = 1, e_ic = (uint32_t)(c.k_w * c.in_c), e_kw = 1;
  }
  solid = flat || fold, taps = flat ? e_kh * e_kw : c.k_h;               /* taps: rows of the kernel with zeros */
  fast = flat || (mode == M_DW && !share && c.k_w <= DW_W && c.k_h <= DW_H && (c.dil_w == 1 || (c.s_w == 1 && c.k_h * MIN(c.dil_w, c.out_w) <= DW_H)));
  if (mode == M_DW && !fast) flags |= F_PLAIN;

  if (!up) part[parts++] = (part_t){.kh = e_kh, .kw = e_kw, .g = 1};
  else {
    const int join = line ? c.up_h : c.out_c % (int)N ? c.up_w : 1;      /* neighbours that may become filters */
    for (int ry = 0, gy; ry < c.up_h; ry += gy) {
      const int ty = ry < fh ? (fh - ry + c.up_h - 1) / c.up_h : 0;
      gy = 1;
      if (line) while (ry + gy < join && (ry + gy < fh ? (fh - ry - gy + c.up_h - 1) / c.up_h : 0) == ty) gy++;
      for (int rx = 0, gx; rx < c.up_w; rx += gx) {
        const int tx = rx < fw ? (fw - rx + c.up_w - 1) / c.up_w : 0;
        gx = 1;
        if (!line) while (rx + gx < c.up_w && gx < join && (rx + gx < fw ? (fw - rx - gx + c.up_w - 1) / c.up_w : 0) == tx) gx++;
        if (parts == MAX_PART) return -1;
        part[parts++] = (part_t){.kh = MAX(ty, 1), .kw = MAX(tx, 1), .dy = c.k_h - MAX(ty, 1), .dx = c.k_w - MAX(tx, 1), .ry = ry, .rx = rx, .g = gy * gx, .none = !ty || !tx};
      }
    }
  }
  for (p = part; p < part + parts; p++) {
    p->filters = p->share = (uint32_t)(c.out_c * p->g), p->fbytes = (uint32_t)(p->kh * p->kw) * e_ic;
    p->words = conv ? (uint32_t)(p->kh * p->kw) * ((e_ic + N - 1) / N) : fast ? (uint32_t)p->kh : (uint32_t)(p->kh * p->kw);
    if (weights && p->words > hw_.words) return -1;      /* whether they fit the local buffer: below */
    most_g = MAX(most_g, (uint32_t)p->g), widest = MAX(widest, p->filters);
  }

  fstep = c.w_step ? (uint32_t)c.w_step : part->fbytes;
  if (conv && weights && hw_.cores > 1 &&                /* cycles per kernel word: computing or loading, whichever takes longer */
      (!up || (parts == 1 && line && !y0 && c.out_h * c.up_h == oh) || (!line && most_g == 1 && !x0 && c.out_w * c.up_w == ow))) {
    const uint32_t g = (widest + N - 1) / N, w = (uint32_t)c.out_w, h = (uint32_t)c.out_h, rows = (h + hw_.cores - 1) / hw_.cores;
    if (MAX(h * w, N) * ((g + hw_.cores - 1) / hw_.cores) < MAX(rows * w, N) * g) by_ch = 1;
  }
  tiles = by_ch ? 1 : hw_.cores;                         /* per round */
  for (p = part; p < part + parts; p++) {
    uint32_t groups = MAX_OC / N;                        /* filters per job: all if their weights fit, otherwise what fits half the weight buffer */
    if (by_ch) p->share = ((p->filters + N - 1) / N + hw_.cores - 1) / hw_.cores * N;
    if (weights) {
      const uint32_t need = share ? p->words : (p->share + N - 1) / N * p->words;
      if (share || (p->share <= MAX_OC && need <= hw_.words)) p->whole = need > half ? F_WHOLE : 0;
      else if (p->words <= half) groups = MIN(groups, half / p->words);
      else groups = MIN(groups, hw_.words / p->words), p->whole = F_WHOLE;
    }
    p->step = groups * N, p->at = all_w;
    all_w = AL8(all_w + (!weights ? 0 : conv ? p->fbytes * p->share : share ? p->fbytes / (uint32_t)c.in_c * 8 : p->fbytes));
    work += (uint32_t)c.out_w * ((p->share + N - 1) / N) * (fast && !flat ? (uint32_t)(c.k_h * MIN(c.s_w, c.k_w)) : p->words);
  }

  /* local output: a pixel of c and a row of c */
  pixel = up && !(by_ch && line) ? (uint32_t)(line ? c.up_h : c.up_w) * (by_ch ? part->share : (uint32_t)c.out_c) : part->share * osz;
  orow = (uint32_t)c.out_w * pixel * (uint32_t)(up && !line ? c.up_h : 1);
  epix = (uint32_t)(c.out_step ? c.out_step : c.out_c) * osz;
  psize = 4 * (by_ch ? part->share : widest);             /* an engine has only those of its filters, unless they are pinned */
  for (int k = 0; k < 3; k++) if (k ? params : mode != M_POOL && c.bias) {
    par[k].at = most_g == 1 ? pinned(par[k].p, 4 * widest) : NONE;
    if (par[k].at == NONE) par[k].load = 1, par[k].at = pbase, pbase += psize;
  }
  if (weights && !up && !zeros) w_pin = pinned(c.weights, conv ? (widest - 1) * fstep + part->fbytes : all_w);
  base = AL8(pbase), free = base < local ? local - base : 0;

#define SPAN(n) ((int64_t)((n) - 1) * c.s_h + (int64_t)(taps - 1) * c.dil_h + 1)
#define GATHER(n) (c.dil_h > 1 && c.s_h == 1 && (n) < c.dil_h && (int64_t)taps * (n) < (solid ? SPAN(n) : MIN(SPAN(n), c.in_h)))
#define ROWS_IN(n) (!erow ? 1 : GATHER(n) ? (int64_t)taps * (n) : solid ? SPAN(n) : MIN(SPAN(n), c.in_h))
#define BYTES(n) ((n) > MAX_DIM || SPAN(n) > MAX_DIM ? (uint64_t)1 << 40 : (uint64_t)ROWS_IN(n) * row + (uint64_t)(n) * orow + 16)
  if (conv && w_pin == NONE && all_w > free / 2)         /* not all weights at once, if two buffers for one job each are smaller */
    for (p = part; p < part + parts; p++) while (p->step > N && 2 * (uint64_t)p->fbytes * p->step > free / 2) p->step -= N;
  for (p = part; p < part + parts; p++) chunk = MAX(chunk, AL8(p->fbytes * MIN(p->step, p->share))), jobs += (p->share + p->step - 1) / p->step;
  if (conv && w_pin == NONE && all_w > free / 2 && 2 * chunk < all_w && all_w + BYTES((c.out_h + (int)tiles - 1) / (int)tiles) > free) resident = 0;
  one = jobs == 1;
  wmem = w_pin != NONE ? 0 : resident ? all_w : 2 * chunk;
  if (wmem + 64 > free) return -1;
  slot = free - wmem;
  {                                                      /* estimated cycles of some tile heights: the best one is taken */
    const int most = (c.out_h + (int)tiles - 1) / (int)tiles;             /* rows per engine if there is one round */
    /* the engine loads the weights of several jobs again for every tile: while it computes the job before, unless they need the whole buffer or
     * come from DRAM at the same time */
    const uint64_t again = one ? 0 : all_w / N, reload = resident ? 0 : (uint64_t)all_w * (by_ch ? hw_.cores : 1) / hw_.bus;
    uint64_t best = ~(uint64_t)0;
    int fit[3] = {0, 0, 0};                                               /* rows that one slot, each of two slots can hold */
    for (int k = 1; k < 3; k++)
      for (int hi = most + 1; hi - fit[k] > 1;) { const int mid = (fit[k] + hi) / 2; if (BYTES(mid) <= slot / (uint32_t)k) fit[k] = mid; else hi = mid; }
    if (!fit[1]) return -1;
    n = slots = 1;
    for (int rounds = 1; rounds <= most; rounds += 1 + rounds / 4) {
      const int m = MIN((most + rounds - 1) / rounds, fit[1]), r = (most + m - 1) / m, k = r > 1 && m <= fit[2] ? 2 : 1;
      const uint64_t in = 40 + reload + (uint64_t)ROWS_IN(m) * row * tiles / hw_.bus, out = 40 + (uint64_t)m * orow * (by_ch ? hw_.cores : tiles) / hw_.bus;
      const uint64_t run = 60 + 12 * jobs + (part->whole || !resident ? (uint64_t)m * work + again : MAX((uint64_t)m * work, again)), once = in + run + out;                     /* loads, jobs and stores overlap from the second round on */
      const uint64_t time = k == 1 ? (uint64_t)r * once : once + MAX(MAX(run, in), out) * (uint64_t)(most - m) / (uint64_t)m;
      if (time < best) best = time, n = m, slots = (uint32_t)k;
    }
  }
  in_room = AL8((uint32_t)ROWS_IN(n) * row), out_room = AL8((uint32_t)n * orow), at = base + wmem;
  if (dry) return 0;
  gap = hw_.bank - 1;                                    /* start of the next bank for the inputs and for each slot of output rows */
#define NEXT(x) (((x) + gap) & ~gap)
  if (NEXT(NEXT(NEXT(at) + slots * in_room) + out_room) + (slots - 1) * out_room > local) gap = 0;

  begin();
  for (int k = 0; k < 3; k++) if (par[k].load) {
    if (!by_ch) { dma(COP_LOAD, 0, par[k].p, par[k].at, psize / most_g, most_g, 0, psize / most_g); continue; }
    for (uint32_t f = 0, m; f < widest; f += m) {
      const uint32_t o = f % (uint32_t)c.out_c, i = f / part->share, mine = f % part->share;
      m = MIN(MIN(widest - f, (uint32_t)c.out_c - o), part->share - mine);
      load(1u << i, par[k].p + o, par[k].at + 4 * mine, 4 * m);
    }
  }
  if (weights && !conv && w_pin == NONE) {
    load(0, c.weights, base, part->fbytes * (share ? 8 : e_ic) / e_ic - zeros);
    if (zeros) same(0, base + part->fbytes - zeros, zeros, 0);
  }
  if (mode != M_POOL && !raw && !params) flags |= F_UNI;
  for (int y = 0, round = 0; y < c.out_h; round++) {
    const uint32_t s = (uint32_t)round % slots, in_l = NEXT(at) + s * in_room, out_0 = NEXT(NEXT(at) + slots * in_room), lrow = erow ? row : 0;
    const uint32_t out_l = s ? NEXT(out_0 + out_room) : out_0;
    const int left = c.out_h - y, each = left >= n * (int)tiles ? n : (left + (int)tiles - 1) / (int)tiles;
    struct { int y, m, top, from, gather; uint32_t c0; } tile[MAX_CORES];
    uint32_t used = 0;
    for (; used < tiles && y < c.out_h; used++) {
      const uint32_t to = by_ch ? 0 : 1u << used;
      const int m = MIN(each, c.out_h - y), top = y * c.s_h - c.pad_t, gather = erow && GATHER(m), end = top + (m - 1) * c.s_h + (c.k_h - 1) * c.dil_h + 1;
      const int from = solid ? top : MIN(MAX(top, 0), c.in_h), last = solid ? end : MIN(end, c.in_h);
      if (gather) for (int k = 0; k < c.k_h; k++) load_rows(&c, to, top + k * c.dil_h, m, in_l + (uint32_t)(k * m) * row, row, erow, solid, pad);
      else if (last > from) load_rows(&c, to, from, last - from, in_l, row, erow, solid, pad);
      tile[used].y = y, tile[used].m = m, tile[used].top = top, tile[used].from = from, tile[used].gather = gather, tile[used].c0 = 0;
      y += m;
    }
    if (by_ch) for (uint32_t c0 = part->share; c0 < widest; c0 += part->share, used++) tile[used] = tile[0], tile[used].c0 = c0;     /* the same rows, the next filters */
    for (p = part; p < part + parts; p++)
      for (uint32_t ch = 0; ch < p->share; ch += p->step, runs++) {
        const uint32_t w = w_pin != NONE ? w_pin + ch * (conv ? fstep : share ? 0 : 1) : base + (!conv ? share ? 0 : ch : resident ? p->at + ch * p->fbytes : (runs & 1) * chunk);
        const int first = p == part && !ch;
        uint32_t all = 0, k[MAX_CORES];
        for (uint32_t i = 0; i < used; i++) if (tile[i].c0 + ch < p->filters) k[i] = MIN(MIN(p->share, p->filters - tile[i].c0) - ch, p->step), all |= 1u << i;
        if (conv && weights && w_pin == NONE && (!round || !resident)) {
          if (!resident && runs) wait_on(all & ~before, COP_SLOT);        /* these had no job in the last run: the one before it may not have read its weights yet */
          if (!by_ch) load_part(&c, p, all, ch, k[0], w, fh, fw, line);
          else for (uint32_t i = 0; i < used; i++) if (all >> i & 1) load_part(&c, p, 1u << i, tile[i].c0 + ch, k[i], w, fh, fw, line);
        }
        before = all;
        room(32 * hw_.cores + 64);
        wait_for(first ? COP_LOADS | COP_STORES : COP_LOADS);      /* stores: of the round before last, from this slot */
        reg(all, R_OP, (uint32_t)mode | flags | p->whole | (mode != M_POOL && c.bias ? 0 : F_BIAS_NULL) | (one && round ? F_KEEP : 0));
        reg(all, R_KERNEL, (uint32_t)p->kh << 24 | (uint32_t)p->kw << 16 | (uint32_t)(solid ? 1 : c.s_h) << 8 | (uint32_t)(flat ? c.s_h : foldx ? 1 : c.s_w));
        reg(all, R_ROWSTEP, flat ? 0 : lrow * (uint32_t)c.s_h), reg(all, R_COLSTEP, flat ? row * (uint32_t)c.s_h : (uint32_t)(c.s_w * c.in_c));
        reg(all, R_DIL, flat ? hw(1, c.dil_h) : hw(c.dil_h, c.dil_w));
        reg(all, R_OUTPIX, pixel), reg(all, R_OUTROW, orow), reg(all, R_FBYTES, w_pin != NONE ? fstep : p->fbytes);
        reg(all, R_OFFS, mode == M_POOL || ones ? 0 : offs(c.in_off, c.out_off)), reg(all, R_ACT, act(c.act_min, c.act_max));
        reg(all, R_QMULT, mode == M_POOL ? 1u << 30 : (uint32_t)c.u_mult), reg(all, R_QSHIFT, mode == M_POOL ? 1 : (uint32_t)c.u_shift & 63);
        reg(all, R_OUT, out_l + ch * osz + (!up || (by_ch && line) ? 0 : line ? (uint32_t)(p->ry * c.out_c) : (uint32_t)(p->ry * c.out_w * c.up_w + p->rx) * (by_ch ? p->share : (uint32_t)c.out_c)));
        for (uint32_t i = 0; i < used; i++) if (all >> i & 1) {
          const uint32_t me = 1u << i, f = tile[i].c0 + ch;
          const int m = tile[i].m, top = tile[i].top + p->dy, side = p->dx - c.pad_l;      /* input position of the part's first tap */
          uint32_t in = in_l + (conv ? 0 : ch), kstep = (uint32_t)(c.dil_w * c.in_c), rstep = (uint32_t)(tile[i].gather ? m : c.dil_h) * lrow, in_hw = hw(MAX_DIM, MAX_DIM), padding = 0;
          if (flat) kstep = rstep, rstep *= (uint32_t)p->kw;
          else if (!solid) {
            in += (uint32_t)side * (uint32_t)c.in_c + (tile[i].gather ? 0 : (uint32_t)(top - tile[i].from) * lrow);
            in_hw = hw(p->none ? 0 : MIN(MAX(c.in_h - MAX(top, 0), 0), MAX_DIM), foldx ? MAX_DIM : MAX(c.in_w - MAX(side, 0), 0));
            padding = hw(top < 0 ? -top : 0, side < 0 ? -side : 0);
          }
          reg(me, R_IN, in), reg(me, R_IN_HW, in_hw), reg(me, R_PAD, padding), reg(me, R_ROW, rstep), reg(me, R_KSTEP, kstep), reg(me, R_OUT_HW, flat ? hw(1, m) : hw(m, c.out_w));
          reg(me, R_CH, hw((int)e_ic, (int)k[i])), reg(me, R_WGT, w + (w_pin != NONE ? tile[i].c0 * fstep : 0));
          for (uint32_t q = 0; q < 3; q++) reg(me, R_BIAS + q, par[q].at + 4 * (par[q].load ? ch : f));
        }
        reg(all, R_CTRL, 1);
        if (first) store_late(all);
      }
    for (uint32_t i = 0; i < used; i++) {
      const uint32_t me = 1u << i, c0 = tile[i].c0, mine = MIN(part->share, widest - c0);
      if (!up) store_later(me, c.out + (size_t)tile[i].y * (size_t)c.out_w * epix + c0 * osz, out_l, mine * osz, (uint32_t)(tile[i].m * c.out_w), (int32_t)epix, pixel);
      else if (by_ch && line) store_later(me, c.out + (size_t)tile[i].y * widest + c0, out_l, mine, (uint32_t)tile[i].m, (int32_t)widest, pixel);
      else {
        const int top = tile[i].y * c.up_h - y0, lo = MAX(top, 0), hi = MIN(top + tile[i].m * c.up_h, oh);
        const uint32_t each_row = orow / (uint32_t)(line ? 1 : c.up_h), skip = (uint32_t)(lo - top), row_ext = (uint32_t)(ow * c.out_c);
        if (hi <= lo) continue;
        if (line) store_later(me, c.out + (size_t)lo * row_ext, out_l + skip * row_ext, row_ext * (uint32_t)(hi - lo), 1, 0, 0);
        else if (by_ch) store_later(me, c.out + (size_t)lo * row_ext + c0, out_l + skip * each_row, mine, (uint32_t)((hi - lo) * ow), c.out_c, part->share);
        else store_later(me, c.out + (size_t)lo * row_ext, out_l + skip * each_row + (uint32_t)(x0 * c.out_c), row_ext, (uint32_t)(hi - lo), (int32_t)row_ext, each_row);
      }
    }
    if (slots == 1) store_late(0), wait_for(COP_ALL);
  }
  store_late(0);
  return finish();
#undef SPAN
#undef GATHER
#undef ROWS_IN
#undef BYTES
#undef NEXT
}

/* npu_fuse.h: note an operator for later; -1: not possible, it has to run now */
static int queueing(void);
static int queue_window(const npu_conv_t *c, int mode, uint32_t flags);
static int queue_elem(const npu_add_t *a, uint32_t flags, const int32_t *table, int period, int slopes);
#define LATER(x) (queueing() && !(x))
static int settle(void);
#define NOW() ((void)(queueing() && settle()))

/* One output row at a time, in pieces: for images with more columns than an engine counts (time series of one row are turned instead), and
 * if the local buffer cannot hold what a whole output row needs. */
static int pieces(const npu_conv_t *c, int mode, uint32_t flags) {
  const int eh = (c->k_h - 1) * MAX(c->dil_h, 1) + 1, ew = (c->k_w - 1) * MAX(c->dil_w, 1) + 1, row = c->custom_row ? c->row_step : c->in_w * c->in_c;
  const int pixel = (c->out_step ? c->out_step : c->out_c) * (flags & F_RAW ? 4 : 1);
  npu_conv_t p = *c;
  int n, rc = -1;
  if (c->out_h < 1 || c->out_w < 2 || c->in_h < 1 || c->s_w < 1 || c->up_h || c->up_w || ew > MAX_DIM) return -1;
  if (mode == M_CONV && (uint32_t)(c->k_h * c->k_w) * (((uint32_t)c->in_c + hw_.n - 1) / hw_.n) > hw_.words) return -1;           /* for split() */
  p.custom_row = 1, p.row_step = row, p.out_h = 1, p.in_h = MIN(eh, c->in_h), p.pad_t = eh - p.in_h, p.pad_l = 0;
  dry = 1;
  for (n = MIN(c->out_w, (MAX_DIM - ew) / c->s_w + 1); n; n /= 2) {
    p.out_w = n, p.in_w = (n - 1) * c->s_w + ew;
    if (!(rc = window_in(&p, mode, flags, hw_.local))) break;
  }
  dry = 0;
  if (rc) return -1;
  npu_batch(1);
  for (int y = 0; y < c->out_h && !rc; y++) for (int x = 0; x < c->out_w && !rc; x += n) {
    const int top = y * c->s_h - c->pad_t, left = x * c->s_w - c->pad_l, t = MAX(top, 0), l = MAX(left, 0), m = MIN(c->out_w - x, n);
    p.in = c->in + (c->ring ? 0 : (ptrdiff_t)t * row) + (ptrdiff_t)l * c->in_c, p.ring_at = c->ring_at + t, p.in_h = MIN(top + eh, c->in_h) - t, p.in_w = MIN(left + (m - 1) * c->s_w + ew, c->in_w) - l;
    p.pad_t = t - top, p.pad_l = l - left, p.out_w = m, p.out = c->out + ((ptrdiff_t)y * c->out_w + x) * pixel;
    rc = window_in(&p, mode, flags, hw_.local);
  }
  return npu_batch(0) ? -1 : rc;
}
static int window(const npu_conv_t *c, int mode, uint32_t flags) {
  int rc;
  if (failed || !probe()) return -1;
  rc = window_in(c, mode, flags, MIN(cop_local, hw_.local));
  if (rc && !failed && cop_local < hw_.local) rc = window_in(c, mode, flags, hw_.local);
  return rc && !failed && !dry ? pieces(c, mode, flags) : rc;
}

/* A filter larger than the weight buffer: some kernel rows at a time. The host adds the INT32 sums up and requantises them. */
static int split(const npu_conv_t *arg) {
  npu_conv_t c_ = *arg;
  const npu_conv_t *const c = (turn(&c_), &c_);
  const int row = c->custom_row ? c->row_step : c->in_w * c->in_c, wrow = c->k_w * c->in_c, fstep = c->w_step ? c->w_step : c->k_h * wrow;
  const int pixel = c->out_step ? c->out_step : c->out_c, words_row = c->k_w * ((c->in_c + (int)hw_.n - 1) / (int)hw_.n), more = batching;
  const int rows = (int)(hw_.most / (uint32_t)words_row ? hw_.most : hw_.words) / words_row;
  const int step = c->out_c * c->out_w <= SUMS ? c->out_c : SUMS / c->out_w & ~7, oh = step ? SUMS / (c->out_w * step) : 0;
  npu_conv_t p = *c;
  int rc = 0;
  if (!rows || !step || c->up_h || c->up_w || c->ring) return -1;
  p.bias = 0, p.w_step = fstep, p.out_step = 0;
  batching = 0, kept_.state = kept_.state ? KEEP_NOT : KEEP_OFF;                            /* the host needs the sums; whatever is in the list runs first */
  for (int ch = 0; ch < c->out_c && !rc; ch += step) {
    const int n = p.out_c = c->out_c - ch < step ? c->out_c - ch : step;
    for (int y = 0; y < c->out_h && !rc; y += oh) {
      const int count = (p.out_h = c->out_h - y < oh ? c->out_h - y : oh) * c->out_w * n;
      for (int k = 0; k < c->k_h && !rc; k += rows) {
        const int top = y * c->s_h - c->pad_t + k * MAX(c->dil_h, 1), skip = top > 0 ? top : 0;           /* input row under kernel row k */
        int32_t *a = sum_rows[k > 0];
        p.k_h = c->k_h - k < rows ? c->k_h - k : rows;
        p.pad_t = skip - top, p.in = c->in + (ptrdiff_t)skip * row, p.in_h = c->in_h - skip;
        p.weights = c->weights + (ptrdiff_t)ch * fstep + k * wrow, p.out = (int8_t *)a;
        if (p.in_h <= 0) for (int i = 0; i < count; i++) a[i] = 0;                      /* padding only */
        else rc = window(&p, M_CONV, F_RAW);
        if (k) for (int i = 0; i < count; i++) sum_rows[0][i] += a[i];
      }
      for (int i = 0; i < count && !rc; i++) {
        const int j = ch + i % n, right = 31 - (c->mult ? c->shift[j] : c->u_shift);
        const int64_t v = (int64_t)(sum_rows[0][i] + (c->bias ? c->bias[j] : 0)) * (c->mult ? c->mult[j] : c->u_mult);
        const int32_t r = (int32_t)((v + ((int64_t)1 << (right - 1))) >> right) + c->out_off;
        c->out[(y * c->out_w + i / n) * pixel + j] = (int8_t)(r < c->act_min ? c->act_min : r > c->act_max ? c->act_max : r);
      }
    }
  }
  batching = more;
  return rc;
}

/* Single pixels with more channels than an engine counts, i.e. dense layers after a large flatten: the channels become rows of a kernel. */
static int many_inputs(npu_conv_t *c) {
  int rows = 2;
  if (c->in_c <= MAX_IC) return 0;
  if (c->k_h != 1 || c->k_w != 1 || c->s_h != 1 || c->s_w != 1 || c->pad_t || c->pad_l || c->custom_row || c->ring || c->up_h || c->up_w || c->in_h != c->out_h || c->in_w != c->out_w) return -1;
  while (rows < 255 && (c->in_c % rows || c->in_c / rows > MAX_IC)) rows++;
  if (c->in_c % rows || c->in_c / rows > MAX_IC) return -1;
  c->out_h *= c->out_w, c->in_h = c->out_h * rows, c->in_w = c->out_w = 1, c->in_c /= rows, c->k_h = c->s_h = rows, c->dil_h = c->dil_w = 0;
  return 0;
}
int npu_conv(const npu_conv_t *arg) {
  npu_conv_t c_ = *arg;
  const npu_conv_t *const c = &c_;
  if (many_inputs(&c_)) return NOW(), -1;
  if (LATER(queue_window(c, M_CONV, 0))) return 0;
  if (!window(c, M_CONV, 0)) return 0;
  return !failed && probe() ? split(c) : -1;
}
int npu_dwconv(const npu_conv_t *c) { return c->in_c != c->out_c ? -1 : LATER(queue_window(c, M_DW, 0)) ? 0 : window(c, M_DW, 0); }
int npu_dwshare(const npu_conv_t *c) { return NOW(), c->in_c == c->out_c ? window(c, M_DW, F_SHARE) : -1; }
int npu_maxpool(const npu_conv_t *c) { return c->in_c != c->out_c ? -1 : LATER(queue_window(c, M_POOL, 0)) ? 0 : window(c, M_POOL, 0); }
int npu_avgpool(const npu_conv_t *c) { return NOW(), c->in_c == c->out_c ? window(c, M_DW, F_ONES) : -1; }
int npu_sumpool(const npu_conv_t *c, int32_t *sums) {
  npu_conv_t t = *c;
  NOW();
  t.out = (int8_t *)sums, t.bias = 0;
  return window(&t, M_DW, F_ONES | F_RAW);
}
int npu_rowsum(const int8_t *in, int rows, int cols, int32_t *sums) {
  npu_conv_t c = {0};
  if (cols > (int)sizeof ones_) return -1;
  NOW();
  for (int i = 0; i < cols && !ones_[cols - 1]; i++) ones_[i] = 1;
  c.in = in, c.weights = ones_, c.out = (int8_t *)sums, c.in_w = c.out_w = rows, c.in_c = cols;
  c.in_h = c.out_h = c.out_c = c.k_h = c.k_w = c.s_h = c.s_w = 1;
  return window(&c, M_CONV, F_RAW);
}
int npu_matvec(const int8_t *x, const int8_t *w, int rows, int cols, int stride, int32_t *out) {
  npu_conv_t c = {0};
  NOW();
  c.in = x, c.weights = w, c.out = (int8_t *)out, c.in_c = cols, c.out_c = rows, c.w_step = stride;
  c.in_h = c.in_w = c.out_h = c.out_w = c.k_h = c.k_w = c.s_h = c.s_w = 1;
  return window(&c, M_CONV, F_RAW);
}
int npu_matvec_rows(int cols) { return cols <= MAX_IC ? MAX_OC : 0; }
int npu_matvec_start(const int8_t *x, const int8_t *w, int rows, int cols, int stride, int32_t *out) { return npu_matvec(x, w, rows, cols, stride, out); }
void npu_finish(void) {}                                 /* npu_matvec_start has already waited */
int npu_wsum(const int8_t *v, int rows, int cols, int stride, const int8_t *w8, int32_t *out) {
  npu_conv_t c = {0};                                    /* the value rows are the pixels of a (rows/128) x 128 image */
  NOW();
  c.in = v, c.weights = w8, c.out = (int8_t *)out, c.k_w = c.in_w = rows > 128 ? 128 : rows, c.k_h = c.in_h = (rows + 127) / 128;
  c.in_c = stride, c.out_c = cols, c.out_h = c.out_w = c.s_h = c.s_w = 1;
  return window(&c, M_DW, F_RAW | F_SHARE);
}

/* ---- element-wise operators: in parts, one per engine and round, two slots ----
 * A quarter of the local buffer (one bank or more) for each of: inputs of slot 0, outputs of slot 0, outputs of slot 1, inputs of slot 1.
 * period > 0: b is the same for every part; it is loaded once and stays behind the first operand of slot 0. */
/* Bytes after which slopes with this period also start at a multiple of the array side; 0: more than there are */
static uint32_t repeat(int period, int slopes) {
  uint32_t n = (uint32_t)period;
  while (n % hw_.n && n <= (uint32_t)slopes) n += (uint32_t)period;
  return n <= (uint32_t)slopes ? n : 0;
}
static int elementwise(const npu_add_t *a, uint32_t flags, const int32_t *table, int period, int slopes) {
  const int unary = (flags & F_UNARY) != 0;
  uint32_t part, quarter, len = (uint32_t)a->len, tab = table ? pinned(table, 1024) : 0, cycle = 0;
  if (a->len <= 0 || !reach(a->a) || !reach(a->out) || (!unary && !reach(a->b)) || (table && !reach(table))) return -1;
  quarter = hw_.local / 4;
  part = MAX(len / 8 / hw_.cores, 2048) + 63 & ~63u;     /* small parts: loading, computing and storing overlap */
  part = MIN(part, MIN(cop_part, (quarter - 1024) / 2 & ~63u));
  if (period && (cycle = repeat(period, slopes)) != 0) {   /* the engine starts them again after `cycle` bytes */
    const uint32_t most = MIN(quarter - 1024 - AL8(cycle), cop_part) & ~63u;
    if (cycle > quarter / 2) return -1;
    part = MAX(MIN(MAX(len / 8 / hw_.cores, 2048), most) / cycle, 1) * cycle, flags |= F_WRAP;
    if (part + cycle > quarter - 1024) return -1;
  } else if (period) {
    part = MAX(MIN(part, (uint32_t)slopes) / (uint32_t)period, 1) * (uint32_t)period;
    if (part > (quarter - 1024) / 2) return -1;
  }
  if (dry) return 0;
  begin();
  if (tab == NONE) tab = 0, load(0, table, 0, 1024);
  for (uint32_t i = 0, round = 0; i < len; round++) {
    const uint32_t la = 1024 + (round & 1) * 3 * quarter, lb = (period ? 1024 : la) + part, lo = quarter * (1 + (round & 1));
    uint32_t used = 0, all, n[MAX_CORES];
    room(16 * hw_.cores + 64);
    for (uint32_t at = i; used < hw_.cores && at < len; at += n[used++]) {
      n[used] = MIN(len - at, part);
      load(1u << used, a->a + at, la, n[used]);
      if (!unary && !period) load(1u << used, a->b + at, lb, n[used]);
    }
    if (period && !round) load(0, a->b, lb, cycle ? cycle : MIN(part, len));
    all = (1u << used) - 1;
    wait_for(COP_LOADS | COP_STORES);
    reg(all, R_OP, M_ADD | flags | (round ? F_KEEP : 0)), reg(all, R_IN, la), reg(all, R_IN2, lb), reg(all, R_OUT, lo), reg(all, R_WGT, tab);
    for (uint32_t k = 0; k < used; k++) reg(1u << k, R_LEN, n[k]);
    if (cycle) reg(all, R_ROWSTEP, cycle);
    reg(all, R_OFFS, offs(0, a->out_off)), reg(all, R_ACT, act(a->act_min, a->act_max));
    reg(all, R_QMULT, (uint32_t)a->out_mult), reg(all, R_QSHIFT, (uint32_t)a->out_shift & 63);
    reg(all, R_T1MULT, (uint32_t)a->a_mult), reg(all, R_T2MULT, (uint32_t)a->b_mult);
    reg(all, R_T1CFG, (uint32_t)a->left_shift << 24 | ((uint32_t)a->a_shift & 63) << 16 | ((uint32_t)a->a_off & 511));
    reg(all, R_T2CFG, ((uint32_t)a->b_shift & 63) << 16 | ((uint32_t)a->b_off & 511));
    reg(all, R_CTRL, 1);
    store_late(all);
    for (uint32_t k = 0; k < used; i += n[k++]) store_later(1u << k, a->out + i, lo, n[k], 1, 0, 0);
  }
  store_late(0);
  return finish();
}
static int elements(const npu_add_t *a, uint32_t flags, const int32_t *table, int period, int slopes) {
  return LATER(queue_elem(a, flags, table, period, slopes)) ? 0 : elementwise(a, flags, table, period, slopes);
}
int npu_add(const npu_add_t *a) { return elements(a, 0, 0, 0, 0); }
int npu_mul(const npu_add_t *a) { return elements(a, F_MUL, 0, 0, 0); }
int npu_prelu(const npu_add_t *a, int period, int slopes) {
  return period <= 0 || slopes < period || a->len % period ? -1 : elements(a, F_MUL | F_PRELU, 0, period, slopes);
}
int npu_requant(const int8_t *in, int8_t *out, int len, int in_off, int out_off, int32_t mult, int shift) {
  npu_add_t a = {in, in, out, len, in_off, 0, out_off, mult, 0, 1 << 30, shift, 0, 1, 0, -128, 127};
  return elements(&a, F_UNARY, 0, 0, 0);
}
int npu_lut(const int8_t *in, int8_t *out, int len, const int32_t table[256]) {
  npu_add_t a = {in, in, out, len, 0, 0, 0, 0, 0, 1 << 30, 0, 0, 1, 0, -128, 127};
  return elements(&a, F_UNARY | F_TABMEM, table, 0, 0);
}

/* ---- copies ----
 * Blocks go through the local buffer. Narrow gaps are cheaper to transfer than to skip: such a side is moved as one span and the
 * engine's strided copy packs or unpacks it (keeping what is in the gaps of the destination). Otherwise the DMA does the strides. */
static int blocks(const int8_t *in, int8_t *out, int len, int n, int ss, int ds, int fill, int value) {
  const uint32_t side = (probe(), MIN(cop_side, hw_.local / 4)), op = M_COPY | (fill ? F_FILL | (uint32_t)(value & 255) << 8 : 0);
  int span_s, span_d, core, m;
  uint32_t ls, ld;
  if (len <= 0 || n <= 0 || !reach(out) || (!fill && !reach(in))) return -1;
  if (n == 1) ss = fill ? 0 : len, ds = len;
  if (ds == len && (fill || ss == len)) {                /* one block: any division will do */
    const int64_t all = (int64_t)len * n;
    if (all > 0x7fffffff) return -1;
    len = all < side / 2 ? (int)all : (int)side / 2, n = (int)((all + len - 1) / len);
    if (all % len) {                                     /* the rest first */
      const int whole = (int)(all / len) * len, more = batching, rc = (batching = 1, blocks(in + (fill ? 0 : whole), out + whole, (int)(all - whole), 1, 0, 0, fill, value));
      batching = more;
      if (rc) return rc;
      n--;
    }
    ss = fill ? 0 : len, ds = len;
  }
  if ((uint32_t)len > side) {                            /* long blocks one by one */
    const int more = batching;
    int rc = 0;
    batching = 1;
    for (int i = 0; i < n && !rc; i++) rc = blocks(in + (ptrdiff_t)i * ss, out + (ptrdiff_t)i * ds, len, 1, 0, 0, fill, value);
    batching = more;
    return rc ? rc : finish();
  }
  span_s = !fill && ss > len && ss - len <= 64, span_d = ds > len && ds - len <= 64;
  ls = fill || !ss ? 0 : (uint32_t)(span_s ? ss : len), ld = (uint32_t)(span_d ? ds : len);
  core = fill || span_d || ls != ld;
  m = (int)((side - (uint32_t)len) / (ls > ld ? ls : ld)) + 1;
  if (m > MAX_DIM) m = MAX_DIM;
  if (n > 8 && (uint32_t)len * (uint32_t)m > 4096) m = MIN(m, MAX((n + 7) / 8, (int)(4096 / (uint32_t)len) + 1));    /* small parts overlap */
  begin();
  for (int i = 0, t = 0; i < n; i += m, t ^= 1) {
    const int k = n - i < m ? n - i : m;
    const uint32_t quarter = hw_.local / 4, li = (uint32_t)t * 3 * quarter, lo = quarter * (uint32_t)(1 + t);      /* as in elementwise() */
    const int8_t *s = fill ? 0 : in + (ptrdiff_t)i * ss;
    int8_t *d = out + (ptrdiff_t)i * ds;
    room(64);
    if (!core) wait_for(COP_STORED);                     /* the part before last still in li? */
    if (fill) {}
    else if (!ss) load(1, s, li, (uint32_t)len);
    else if (span_s) load(1, s, li, (uint32_t)((k - 1) * ss + len));
    else dma(COP_LOAD, 1, s, li, (uint32_t)len, (uint32_t)k, ss, (uint32_t)len);
    if (span_d) wait_for(COP_STORES), load(1, d, lo, (uint32_t)((k - 1) * ds + len)); /* the part before last may still be leaving lo */
    wait_for(core ? COP_LOADS | COP_STORES : COP_LOADS);
    if (core) {
      reg(1, R_OP, op), reg(1, R_LEN, (uint32_t)len), reg(1, R_COLSTEP, ls), reg(1, R_OUTPIX, ld), reg(1, R_OUT_HW, hw(1, k)), reg(1, R_IN, li), reg(1, R_OUT, lo);
      reg(1, R_CTRL, 1);
      store_late(1);
    }
    if (span_d) store_later(1, d, lo, (uint32_t)((k - 1) * ds + len), 1, 0, 0);
    else store_later(1, d, core ? lo : li, (uint32_t)len, (uint32_t)k, ds, (uint32_t)len);
    if (!core) store_late(0);                            /* right away, so that this slot is free when its turn comes */
  }
  store_late(0);
  return finish();
}
int npu_copy(const int8_t *in, int8_t *out, int len, int n, int src_step, int dst_step) { return NOW(), blocks(in, out, len, n, src_step, dst_step, 0, 0); }
int npu_fill(int8_t *out, int8_t value, int len, int n, int dst_step) { return NOW(), blocks(0, out, len, n, 0, dst_step, 1, value); }

/* ---- what npu.h offers for tensors the NPU cannot reach directly: here it reaches all of them ---- */
static struct { int8_t *p; uint32_t size, used; } work;  /* scratch memory for the kernels, ordinary DRAM */
void npu_set_work(void *p, uint32_t bytes) { work.p = (int8_t *)p, work.size = bytes, work.used = 0; }
uint32_t npu_work_mark(void) { return work.used; }
void npu_work_release(uint32_t mark) { work.used = mark; }
uint32_t npu_work_left(void) { return work.size > work.used + 32 ? work.size - work.used - 32 : 0; }
int8_t *npu_work_alloc(uint32_t n) {
  const uint32_t at = AL8(work.used);
  if (at + n + 4 > work.size) return 0;
  return work.used = at + n, work.p + at;
}
int npu_addr(const void *p, uint32_t *addr) { return *addr = 0, reach(p) ? 0 : -1; }    /* "can the NPU use this?" */
int npu_is_ext(const void *p) { (void)p; return 0; }
const int8_t *npu_view(const int8_t *p, uint32_t n) { (void)n; return p; }
int8_t *npu_view_out(int8_t *p, uint32_t n) { (void)n; return p; }
int npu_view_store(int8_t *p, const int8_t *view, uint32_t n) { (void)n; return p == view ? 0 : -1; }
const int8_t *npu_stage_in(const void *src, uint32_t n, uint32_t at) { (void)n, (void)at; return (const int8_t *)src; }

#include "npu_fuse.h"
int npu_recover(void) {
  failed = batching = dry = 0, n_late = 0, words = 0;
  drop_queue();
  if (!probe()) return -1;
  if (pin_.n) return load_pinned();                      /* they may have been lost, or have never arrived */
  put((uint64_t)COP_NOP << 56);
  return finish();
}
static int scratch(const void *p) {
  const uint8_t *const q = (const uint8_t *)p;
  return p && ((q >= (const uint8_t *)work.p && q < (const uint8_t *)work.p + work.size) || (q >= npu_stage && q < npu_stage + NPU_STAGE_BYTES));
}
