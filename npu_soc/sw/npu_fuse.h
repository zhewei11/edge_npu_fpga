/* SPDX-License-Identifier: Apache-2.0
 * Part of npu_cop.c: consecutive operators whose tensors stay in the local buffers.
 *
 * Between npu_fuse(1) and npu_fuse(0) the operators below are only noted. The queue is run when something else needs its results (npu_sync).
 * It is cut into runs. In a run every engine owns the same share of the rows of every tensor, H * e / engines .. H * (e + 1) / engines, and keeps
 * them in its local buffer for the next operators. A kernel also needs some of its neighbours' rows (the halo): their owners store these to
 * DRAM and the others load them. Everything else goes to DRAM only if an operator outside the run needs it, so npu_dead() matters:
 * it says that nobody reads a tensor any more.
 *
 * plan() places tensors, weights and parameters of a run in the local buffer: every block has a first and a last operator. If that fails, the
 * run is made shorter. emit() writes the commands. It keeps a record of what engines and DMA may still be doing (busy_*) and
 * waits exactly where the next command would touch the same bytes, on the chip or in DRAM. */

enum { MAX_Q = 128, MAX_T = 3 * MAX_Q, MAX_B = 5 * MAX_Q, TABLES = 32, SLOPES = 4096, SPANS = 24 };
enum { K_WINDOW, K_ELEM, K_WIDEN, K_RESIZE };

typedef struct {
  int8_t *p;
  uint32_t bytes, row;                                   /* in DRAM; bytes per row, 0: not known */
  int h, made, first, last, dead, store, after;          /* rows; operator that writes it (-1: none in the queue), first and last that read it; store: needed in DRAM;
                                                          * after: contains results of this operator and others, so it must come from DRAM */
  /* in a run: */
  int lo[MAX_CORES], hi[MAX_CORES];                      /* rows an engine holds */
  int from[MAX_CORES], to[MAX_CORES];                    /* rows it computes: its own, or if `wide` all that it holds */
  int base[MAX_CORES];                                   /* row at local address `at` */
  int halo, wide, strips, loaded, stored, block;         /* halo: an engine needs rows of others; strips > 1: held some rows at a time */
  uint32_t at, lrow, side;                               /* bytes per row on the chip, of them padding on the left */
} tensor_t;
typedef struct {
  int kind, mode, in[2], out, alone, period, slopes, wblock, loaded, fold, ahead;          /* fold: kernel columns as channels; ahead: operators by which constants are loaded early */
  uint32_t flags, wbytes, pbytes, words, step;
  npu_conv_t c;
  npu_add_t a;
  const int32_t *table;
} qop_t;
typedef struct { int from, to, root, lo[MAX_CORES], hi[MAX_CORES]; uint32_t row, size, at; } block_t;         /* operators during which it is needed */

static qop_t q_[MAX_Q];
static tensor_t t_[MAX_T];
static block_t b_[MAX_B];
static int nq_, nt_, nb_, fusing, running;
static int32_t tables_[TABLES][256] NPU_DMA __attribute__((aligned(64)));
static int8_t slopes_[TABLES][SLOPES] NPU_DMA __attribute__((aligned(64)));
static int fuse_mapped(void) { return mapped(tables_) && mapped(slopes_); }
static int n_tables, n_slopes;
struct npu_fuse_stats npu_fuse_stats;

#ifdef COP_TRACE                                         /* cop_model.h: when the command list reaches an operator */
void cop_trace(uint32_t word, int op, int what);
#define TRACE(op, what) cop_trace(words, op, what)
#else
#define TRACE(op, what) ((void)0)
#endif
static int own(int h, int e) { return h * e / (int)hw_.cores; }

typedef struct { int whole, frac; } at_t;                /* bilinear enlargement by s: output i lies between inputs whole and whole + 1 */
static at_t between(int i, int s, int half);
static uint32_t probe_cores(int h) { return probe() ? ((uint32_t)h + hw_.cores - 1) / hw_.cores : 0; }      /* the largest share of h rows */

/* ---- the queue ---- */
static int overlap(const int8_t *a, uint32_t n, const int8_t *b, uint32_t m) { return a < b + m && b < a + n; }
static int written_by(const tensor_t *t) {               /* the last operator that writes some of these bytes before they are read */
  int made = -1;
  for (const tensor_t *u = t; u-- > t_;) if (overlap(t->p, t->bytes, u->p, u->bytes)) made = MAX(made, u->made);
  return made;
}
static int tensor_in(const int8_t *p, uint32_t bytes, int h, uint32_t row) {               /* what an operator reads: the latest contents of these bytes */
  int i = nt_, seen = 0;
  while (i-- > 0) if (overlap(p, bytes, t_[i].p, t_[i].bytes)) {
    if (t_[i].p == p && t_[i].bytes == bytes && (!h || !t_[i].h || t_[i].h == h)) {
      if (h) t_[i].h = h, t_[i].row = row;
      return i;
    }
    for (int k = i; k >= 0; k--) if (t_[k].made >= 0 && overlap(p, bytes, t_[k].p, t_[k].bytes)) t_[k].store = seen = 1;       /* seen in another way: through DRAM */
    break;
  }
  t_[nt_] = (tensor_t){.p = (int8_t *)p, .bytes = bytes, .row = row, .h = h, .made = -1, .first = nq_, .last = nq_, .after = -1};
  if (seen) t_[nt_].after = written_by(&t_[nt_]);
  return nt_++;
}
static int tensor_out(int8_t *p, uint32_t bytes, int h, uint32_t row) {
  for (int i = 0; i < nt_; i++) if (t_[i].p >= p && t_[i].p + t_[i].bytes <= p + bytes) t_[i].dead = 1;        /* overwritten, so nobody can want it later */
  t_[nt_] = (tensor_t){.p = p, .bytes = bytes, .row = row, .h = h, .made = nq_, .first = MAX_Q, .last = -1, .after = -1};
  return nt_++;
}
static void run_queue(void);
static int settle(void) {                                /* the operators in the queue come before the next one */
  if (running) return 0;
  if (nq_) {
    const int constants = n_tables + n_slopes;
    run_queue();
    if (!batching || constants) flush();                 /* the next operators will note their tables in the same place */
  }
  return failed ? -1 : 0;
}
int npu_sync(void) {
  if (!running) settle(), flush();                       /* also in the middle of a batch */
  return failed ? -1 : 0;
}
int npu_fuse(int on) {
  const int rc = on ? 0 : npu_sync();
  fusing = on;
  return rc;
}
void npu_dead(const void *p, uint32_t n) {
  for (int i = nt_; i-- > 0;) if (overlap((const int8_t *)p, n, t_[i].p, t_[i].bytes)) {
    if (t_[i].p == (const int8_t *)p && t_[i].bytes == n) t_[i].dead = 1;
    return;
  }
}
static int queueing(void) { return fusing && !running; }
static int may_queue(void) { return nq_ < MAX_Q && nt_ + 3 <= MAX_T; }
static int scratch(const void *p);                       /* memory that a kernel uses again */
static void push(qop_t *o) {
  for (int k = 0; k < 2; k++) if (o->in[k] >= 0) {
    tensor_t *const t = &t_[o->in[k]];
    if (t->first > nq_) t->first = nq_;
    t->last = nq_;
  }
  q_[nq_++] = *o;
}

/* 0: noted. -1: the caller has to do it now (the queue has been run). */
static int queue_window(const npu_conv_t *c, int mode, uint32_t flags) {
  qop_t o = {.kind = K_WINDOW, .mode = mode, .flags = flags, .c = *c, .in = {-1, -1}, .out = -1};
  int rc;
  if (!may_queue()) settle();
  if (flags || c->up_h || c->up_w || c->ring || c->custom_row || c->out_step || c->w_step || scratch(c->in) || scratch(c->out) || scratch(c->weights) || scratch(c->bias) || scratch(c->mult)) return settle(), -1;
  dry = 1, rc = window(c, mode, flags), dry = 0;
  if (rc) return settle(), -1;
  o.alone = c->in_w == 1 || c->out_h < 2;                /* time series: npu_cop.c computes them in a better way */
  o.in[0] = tensor_in(c->in, (uint32_t)(c->in_h * c->in_w * c->in_c), c->in_h, (uint32_t)(c->in_w * c->in_c));
  o.out = tensor_out(c->out, (uint32_t)(c->out_h * c->out_w * c->out_c), c->out_h, (uint32_t)(c->out_w * c->out_c));
  return push(&o), 0;
}
static int queue_elem(const npu_add_t *a, uint32_t flags, const int32_t *table, int period, int slopes) {
  qop_t o = {.kind = K_ELEM, .mode = M_ADD, .flags = flags, .a = *a, .table = table, .period = period, .slopes = slopes, .in = {-1, -1}, .out = -1};
  const int unary = (flags & F_UNARY) != 0;
  int rc;
  tensor_t *x, *y = 0;
  if (!may_queue() || (table && n_tables == TABLES) || (period && n_slopes == TABLES)) settle();
  if (scratch(a->a) || scratch(a->out) || (!unary && !period && scratch(a->b)) || slopes > SLOPES) return settle(), -1;
  dry = 1, rc = elementwise(a, flags, table, period, slopes), dry = 0;
  if (rc) return settle(), -1;
  if (table) { int32_t *const mine = tables_[n_tables++]; for (int i = 0; i < 256; i++) mine[i] = table[i]; o.table = mine; }          /* the caller's copy is reused */
  if (period) { int8_t *const mine = slopes_[n_slopes++]; for (int i = 0; i < slopes; i++) mine[i] = a->b[i]; o.a.b = mine; }
  o.in[0] = tensor_in(a->a, (uint32_t)a->len, 0, 0), x = &t_[o.in[0]];
  if (!unary && !period) {
    o.in[1] = tensor_in(a->b, (uint32_t)a->len, x->h, x->row), y = &t_[o.in[1]];
    if (y->h && !x->h) x->h = y->h, x->row = y->row;
  }
  o.out = tensor_out(a->out, (uint32_t)a->len, t_[o.in[0]].h, t_[o.in[0]].row);
  return push(&o), 0;
}
/* n pixels of ic channels -> oc channels, the new ones have this value */
int npu_widen(const int8_t *in, int8_t *out, int n, int ic, int oc, int value) {
  qop_t o = {.kind = K_WIDEN, .mode = M_COPY, .in = {-1, -1}, .out = -1};
  int i;
  if (!queueing() || !reach(in) || !reach(out)) return -1;
  if (!may_queue()) settle();
  if (scratch(in) || scratch(out)) return -1;
  i = o.in[0] = tensor_in(in, (uint32_t)(n * ic), 0, 0);
  o.c.in = in, o.c.out = out, o.c.in_w = n, o.c.in_c = ic, o.c.out_c = oc, o.c.act_min = value;
  if (t_[i].h && t_[i].row % (uint32_t)ic) return settle(), -1;
  o.out = tensor_out(out, (uint32_t)(n * oc), t_[i].h, t_[i].row / (uint32_t)ic * (uint32_t)oc);
  return push(&o), 0;
}

/* bilinear, sy and sx times larger */
int npu_enlarge(const int8_t *in, int8_t *out, int h, int w, int ch, int sy, int sx, int half) {
  qop_t o = {.kind = K_RESIZE, .mode = M_DW, .in = {-1, -1}, .out = -1};
  const uint32_t row = (uint32_t)(w * ch), rows = probe_cores(h * sy);
  const int oney = half ? 2 * sy : sy, onex = half ? 2 * sx : sx;
  int8_t *w8;
  if (!queueing() || !reach(in) || !reach(out)) return -1;
  if (!may_queue() || n_slopes == TABLES) settle();
  if (scratch(in) || scratch(out) || sy * (sx + 1) * 32 > SLOPES || w > MAX_DIM || h * sy > MAX_DIM || h * sy < 2 || (uint64_t)rows * sx * row + (rows / (uint32_t)sy + 3) * row + SLOPES + 128 > MIN(cop_local, hw_.local)) return settle(), -1;
  w8 = slopes_[n_slopes++];
  for (int p = 0; p < sy; p++) for (int g = 0; g <= sx; g++) {           /* g = sx: a single column */
    const int fy = between(p, sy, half).frac, fx = g < sx ? between(g, sx, half).frac : 0, cols = g < sx ? 2 : 1;
    for (int k = 0; k < 2 * cols; k++) for (int b = 0; b < 8; b++) w8[(p * (sx + 1) + g) * 32 + k * 8 + b] = (int8_t)((k / cols ? fy : oney - fy) * (k % cols ? fx : onex - fx));
  }
  o.a.b = w8, o.slopes = sy * (sx + 1) * 32;
  o.c.in_h = h, o.c.in_w = w, o.c.in_c = o.c.out_c = ch, o.c.up_h = sy, o.c.up_w = sx, o.c.dil_h = half, o.c.u_shift = 1 - __builtin_ctz((unsigned)(oney * onex));
  o.in[0] = tensor_in(in, (uint32_t)h * row, h, row);
  o.out = tensor_out(out, (uint32_t)(h * sy * sx) * row, h * sy, (uint32_t)sx * row);
  return push(&o), 0;
}

/* ---- what may still be going on ---- */
typedef struct { uint32_t lo, hi; } span_t;
typedef struct { span_t s[SPANS]; int n; } spans_t;
typedef struct { span_t early, late[2], out; int nl; } busy_job_t;       /* early: weights and parameters, read before the job runs */
typedef struct { const int8_t *lo, *hi; } xspan_t;
static busy_job_t busy_job[MAX_CORES][2];                /* the last two jobs of an engine: the first may be running, the other one waits */
static int busy_jobs[MAX_CORES];
static spans_t busy_load[MAX_CORES], busy_store[MAX_CORES];
static xspan_t busy_xload[SPANS], busy_xstore[SPANS];    /* in DRAM */
static int busy_xloads, busy_xstores;

static void idle_loads(void) { for (int e = 0; e < MAX_CORES; e++) busy_load[e].n = 0; busy_xloads = 0; }
static void idle_stores(void) { for (int e = 0; e < MAX_CORES; e++) busy_store[e].n = 0; busy_xstores = 0; }
static void idle_all(void) { idle_loads(), idle_stores(); for (int e = 0; e < MAX_CORES; e++) busy_jobs[e] = 0; }
static void wait_loads(void) { wait_for(COP_LOADS), idle_loads(); }
static void wait_stores(void) { wait_for(COP_STORES), idle_stores(); }
static void job_taken(int e) {                           /* the last job is running */
  if (busy_jobs[e] == 2) busy_job[e][0] = busy_job[e][1], busy_jobs[e] = 1;
  if (busy_jobs[e]) busy_job[e][0].early = (span_t){0, 0};
}
static int hits(span_t a, span_t b) { return a.lo < b.hi && b.lo < a.hi; }
static int hits_any(span_t a, const spans_t *s) { for (int i = 0; i < s->n; i++) if (hits(a, s->s[i])) return 1; return 0; }
static int xhits(const int8_t *lo, const int8_t *hi, const xspan_t *s, int n) { for (int i = 0; i < n; i++) if (lo < s[i].hi && s[i].lo < hi) return 1; return 0; }
/* Until no job of these engines touches a[e]; reads: a is only read, so other readers do not matter */
static void wait_jobs(uint32_t cores, const span_t *a, int reads) {
  uint32_t slot = 0, idle = 0;
  for (uint32_t e = 0; e < hw_.cores; e++) if (cores >> e & 1) for (int k = 0; k < busy_jobs[e]; k++) {
    const busy_job_t *const j = &busy_job[e][k];
    int hit = hits(a[e], j->out);
    if (!reads) for (int i = 0; i < j->nl; i++) hit |= hits(a[e], j->late[i]);
    if (hit && k == busy_jobs[e] - 1) idle |= 1u << e;
    else if (hit || (!reads && hits(a[e], j->early))) slot |= 1u << e;
  }
  slot &= ~idle;
  if (slot) wait_on(slot, COP_SLOT);
  if (idle) wait_on(idle, COP_CORE);
  for (uint32_t e = 0; e < hw_.cores; e++) { if (slot >> e & 1) job_taken((int)e); if (idle >> e & 1) busy_jobs[e] = 0; }
}
/* rows blocks of len bytes; a load may go to the same place in several engines */
static void move(int op, uint32_t cores, const int8_t *ext, uint32_t local, uint32_t len, uint32_t rows, int32_t estep, uint32_t lstep) {
  const span_t s = {local, local + (rows - 1) * lstep + len};
  const int8_t *const end = ext + (ptrdiff_t)(rows - 1) * estep + len;
  span_t all[MAX_CORES];
  int l = 0, st = 0;
  if (!len || !rows) return;
  room(8);
  for (uint32_t e = 0; e < hw_.cores; e++) {
    all[e] = s;
    if (!(cores >> e & 1)) continue;
    st |= op == COP_LOAD && (hits_any(s, &busy_store[e]) || busy_load[e].n == SPANS);
    l |= (op == COP_STORE && hits_any(s, &busy_load[e])) || busy_load[e].n == SPANS;
    st |= busy_store[e].n == SPANS;
  }
  if (op == COP_LOAD) st |= xhits(ext, end, busy_xstore, busy_xstores), l |= busy_xloads == SPANS;
  else l |= xhits(ext, end, busy_xload, busy_xloads), st |= busy_xstores == SPANS;
  if (l) wait_loads();
  if (st) wait_stores();
  wait_jobs(cores, all, op == COP_STORE);
  dma(op, cores, ext, local, len, rows, estep, lstep);
  for (uint32_t e = 0; e < hw_.cores; e++) if (cores >> e & 1) { spans_t *const b = op == COP_LOAD ? &busy_load[e] : &busy_store[e]; b->s[b->n++] = s; }
  if (op == COP_LOAD) busy_xload[busy_xloads++] = (xspan_t){ext, end};
  else busy_xstore[busy_xstores++] = (xspan_t){ext, end}, npu_fuse_stats.stored += len * rows;
}
/* Start the job in the registers of these engines, once nothing it touches is in use. */
static void start_job(uint32_t cores, const busy_job_t *j) {
  span_t s[MAX_CORES];
  int l = 0, st = 0;
  for (uint32_t e = 0; e < hw_.cores; e++) if (cores >> e & 1) {
    job_taken((int)e);                                   /* its registers could be written */
    l |= hits_any(j[e].early, &busy_load[e]) || hits_any(j[e].out, &busy_load[e]);
    for (int i = 0; i < j[e].nl; i++) l |= hits_any(j[e].late[i], &busy_load[e]);
    st |= hits_any(j[e].out, &busy_store[e]);
    s[e] = j[e].early;
  }
  if (l) wait_loads();
  if (st) wait_stores();
  wait_jobs(cores, s, 1);                                /* weights are read while the job before is still running */
  reg(cores, R_CTRL, 1);
  for (uint32_t e = 0; e < hw_.cores; e++) if (cores >> e & 1) busy_job[e][busy_jobs[e]++] = j[e];
}

/* ---- planning ---- */
static at_t between(int i, int s, int half) {
  const int v = 2 * i + 1 - s;                           /* in units of 1 / 2s */
  if (!half) return (at_t){i / s, i % s};
  return (at_t){v < 0 ? -1 : v / (2 * s), v < 0 ? v + 2 * s : v % (2 * s)};
}
static void reads(const qop_t *o, int in_h, int y0, int y1, int *a, int *b) {              /* input rows for the output rows y0 .. y1 */
  *a = y0, *b = y1;
  if (y0 >= y1) { *a = *b = 0; return; }
  if (o->kind == K_RESIZE) { *a = MAX(between(y0, o->c.up_h, o->c.dil_h).whole, 0), *b = MIN(between(y1 - 1, o->c.up_h, o->c.dil_h).whole + 1, in_h - 1) + 1; return; }
  if (o->kind != K_WINDOW) return;
  *a = MAX(y0 * o->c.s_h - o->c.pad_t, 0);
  *b = MIN((y1 - 1) * o->c.s_h - o->c.pad_t + (o->c.k_h - 1) * MAX(o->c.dil_h, 1) + 1, in_h);
  if (*b <= *a) *a = *b = 0;
}
static int cores_with_rows(int h) { int n = 0; for (int e = 0; e < (int)hw_.cores; e++) n += own(h, e + 1) > own(h, e); return n; }
static int new_block(int from, int to, uint32_t size) {
  b_[nb_] = (block_t){.from = from, .to = to, .size = size, .root = nb_};
  for (int e = 0; e < MAX_CORES; e++) b_[nb_].lo[e] = 1 << 30, b_[nb_].hi[e] = -1;
  return nb_++;
}
static int root(int b) { while (b_[b].root != b) b = b_[b].root; return b; }
static int whole(const qop_t *o) { return o->kind == K_ELEM || (o->kind == K_WINDOW && (uint32_t)o->c.out_c <= o->step); }        /* rows can be computed in parts without loading weights again */

/* Constants of an operator: weights, then bias, multipliers, shifts; or a table or slopes. How many filters per job. */
static void constants(qop_t *o) {
  const uint32_t N = hw_.n, half = hw_.words / 2;
  const npu_conv_t *const c = &o->c;
  uint32_t need, groups = MAX_OC / N;
  o->wbytes = o->pbytes = 0, o->step = 0, o->flags &= ~F_WHOLE;
  if (o->kind == K_WIDEN) return;
  if (o->kind == K_ELEM || o->kind == K_RESIZE) { o->wbytes = o->table ? 1024 : (uint32_t)o->slopes; return; }
  if (o->mode != M_POOL) {
    const int conv = o->mode == M_CONV, k = c->k_h * c->k_w, dw = MAX(c->dil_w, 1);
    const int fast = !conv && c->k_w <= DW_W && c->k_h <= DW_H && (dw == 1 || (c->s_w == 1 && c->k_h * MIN(dw, c->out_w) <= DW_H));
    if (!conv && !fast) o->flags |= F_PLAIN;
    o->words = o->fold ? (uint32_t)c->k_h * (((uint32_t)(c->k_w * c->in_c) + N - 1) / N) : conv ? (uint32_t)k * (((uint32_t)c->in_c + N - 1) / N) : fast ? (uint32_t)c->k_h : (uint32_t)k;
    o->wbytes = AL8((uint32_t)(k * c->in_c) * (conv ? (uint32_t)c->out_c : 1)), o->pbytes = (uint32_t)c->out_c * 4 * (c->mult ? 3 : 1);
    need = ((uint32_t)c->out_c + N - 1) / N * o->words;
    if ((uint32_t)c->out_c <= MAX_OC && need <= hw_.words) o->flags |= need > half ? F_WHOLE : 0;
    else if (o->words <= half) groups = MIN(groups, half / o->words);
    else groups = MIN(groups, hw_.words / o->words), o->flags |= F_WHOLE;
    if (!c->mult) o->flags |= F_UNI;
    if (!c->bias) o->flags |= F_BIAS_NULL;
  } else o->flags |= F_BIAS_NULL;
  o->step = groups * N;
}
static uint32_t row_cycles(const qop_t *o) {             /* of an engine, for one output row */
  const npu_conv_t *const c = &o->c;
  const uint32_t groups = ((uint32_t)c->out_c + hw_.n - 1) / hw_.n;
  if (o->kind != K_WINDOW) return t_[o->out].row / hw_.n * 2;
  if (o->mode == M_DW && !(o->flags & F_PLAIN)) return (uint32_t)(c->out_w * c->k_h * MIN(c->s_w, c->k_w)) * groups;
  return (uint32_t)c->out_w * groups * (o->mode == M_POOL ? (uint32_t)(c->k_h * c->k_w) : o->words);
}
static int inner(const tensor_t *t, int i, int j) { return t->made >= i && t->dead && !t->store && t->last < j; }             /* never leaves the chip */
static int cuttable(const tensor_t *t, int i, int j) {   /* its operator and the only one that reads it can take turns, some rows at a time */
  const qop_t *const a = t->made < i ? 0 : &q_[t->made], *const b = a + 1;
  return a && inner(t, i, j) && t->first == t->made + 1 && t->last == t->first && a->kind == K_WINDOW && b->kind == K_WINDOW && whole(a) && whole(b) && t_[a->in[0]].strips == 1;
}
static void strip(const tensor_t *t, int e, int s, int *y0, int *y1, int *a, int *b) {     /* strip s: output rows of the reader, rows of t */
  const qop_t *const o = &q_[t->last];
  const tensor_t *const z = &t_[o->out];
  const int lo = z->from[e], n = z->to[e] - lo;
  *y0 = lo + n * s / t->strips, *y1 = lo + n * (s + 1) / t->strips;
  reads(o, t->h, *y0, *y1, a, b);
}

/* Which rows each engine computes and holds, blocks and addresses for operators i .. j - 1. -1: all fits; otherwise a block without room */
static int plan(int i, int j) {
  static short order[MAX_B];
  const uint32_t space = MIN(cop_local, hw_.local);
  const int C = (int)hw_.cores;
  int n = 0;
  nb_ = 0;
  for (int k = i; k < j; k++) for (int s = 0; s < 3; s++) {
    const int x = s < 2 ? q_[k].in[s] : q_[k].out;
    tensor_t *const t = x < 0 ? 0 : &t_[x];
    if (!t) continue;
    t->block = -1, t->halo = t->wide = 0, t->lrow = t->row, t->side = 0;
    for (int e = 0; e < C; e++) t->lo[e] = 1 << 30, t->hi[e] = -1;
  }
  for (int k = j; k-- > i;) {                            /* backwards: what the readers of a tensor need is known */
    qop_t *const o = &q_[k];
    tensor_t *const z = &t_[o->out], *const x = &t_[o->in[0]];
    uint32_t missing = 0;
    int most = 0, mine = 0;
    o->fold = 0;
    if (o->kind == K_WINDOW && o->mode == M_CONV && x->made < i && x->first == k && x->last == k && o->c.k_w > 1 && MAX(o->c.dil_w, 1) == 1 && o->c.in_c % (int)hw_.n) {
      const int right = MAX((o->c.out_w - 1) * o->c.s_w + o->c.k_w - o->c.pad_l - o->c.in_w, 0), all = o->c.k_w * o->c.in_c, N = (int)hw_.n;
      if (all <= MAX_IC && (all + N - 1) / N < o->c.k_w * ((o->c.in_c + N - 1) / N) && MAX(right, o->c.pad_l) * o->c.in_c <= 64)            /* columns of the kernel as channels: padding must be there */
        o->fold = 1, x->side = (uint32_t)(o->c.pad_l * o->c.in_c), x->lrow = x->row + x->side + (uint32_t)(right * o->c.in_c);
    }
    constants(o);
    for (int e = 0; e < C; e++) if (z->hi[e] > z->lo[e]) {
      const int a = own(z->h, e), b = own(z->h, e + 1);
      missing += (uint32_t)(MAX(MIN(a, z->hi[e]) - z->lo[e], 0) + MAX(z->hi[e] - MAX(b, z->lo[e]), 0)), most = MAX(most, z->hi[e] - z->lo[e]), mine = MAX(mine, b - a);
    }
    if (z->strips > 1) z->wide = 1;
    else if (missing && inner(z, i, j)) {                /* compute the neighbours' rows too, or let them come through DRAM? */
      const uint32_t in = o->in[1] >= 0 ? x->row + t_[o->in[1]].row : x->row;
      z->wide = (uint32_t)MAX(most - mine, 0) * row_cycles(o) + 2 * missing * in / hw_.bus < 2 * missing * z->row / hw_.bus + 200;
    }
    for (int e = 0; e < C; e++) {
      const int a = own(z->h, e), b = own(z->h, e + 1), some = z->hi[e] > z->lo[e];
      if (z->wide) z->from[e] = some ? z->lo[e] : 0, z->to[e] = some ? z->hi[e] : 0;
      else {
        z->from[e] = a, z->to[e] = b;
        if (b > a) z->lo[e] = MIN(z->lo[e], a), z->hi[e] = MAX(z->hi[e], b);
        if (some && b > a && (z->lo[e] < a || z->hi[e] > b)) z->halo = 1;
        if (some && b == a) z->halo = 1;
      }
      for (int s = 0, p, q; s < 2; s++) if (o->in[s] >= 0) {
        tensor_t *const t = &t_[o->in[s]];
        reads(o, t->h, z->from[e], z->to[e], &p, &q);
        if (q > p) t->lo[e] = MIN(t->lo[e], p), t->hi[e] = MAX(t->hi[e], q);
      }
    }
  }
  for (int k = i; k < j; k++) {                          /* blocks */
    qop_t *const o = &q_[k];
    const int cut = t_[o->out].strips > 1, after_cut = o->in[0] >= 0 && t_[o->in[0]].strips > 1 && t_[o->in[0]].made >= i;             /* operators k and k + 1 at the same time */
    o->wblock = o->wbytes + o->pbytes ? new_block(MAX(k - MAX(o->ahead, after_cut), i), k + cut, o->wbytes + o->pbytes) : -1;
    for (int s = 0; s < 3; s++) {
      const int id = s < 2 ? o->in[s] : o->out;
      tensor_t *const t = id < 0 ? 0 : &t_[id];
      block_t *b;
      int from, to;
      if (!t) continue;
      if (t->block >= 0) { if (cut && s < 2) b_[root(t->block)].to = MAX(b_[root(t->block)].to, k + 1); continue; }
      from = s == 2 ? k - after_cut : MAX(k - o->ahead, i), to = MAX(MIN(MAX(t->last, k), j - 1), k + (cut && s < 2));
      if (s == 2 && to < j - 1 && to == k) to = k + 1;   /* it is stored once the next operator runs */
      b = &b_[t->block = new_block(from, to, 0)];
      b->row = t->lrow;
      for (int e = 0; e < C; e++) if (t->hi[e] > t->lo[e]) b->lo[e] = t->lo[e], b->hi[e] = t->hi[e];
      if (t->strips > 1 && t->made >= i) {               /* room for one strip */
        int rows = 0;
        for (int e = 0; e < C; e++) for (int q = 0, y0, y1, p0, p1; q < t->strips; q++) strip(t, e, q, &y0, &y1, &p0, &p1), rows = MAX(rows, p1 - p0);
        b->size = (uint32_t)rows * t->lrow, b->row = 0;
      }
      if (s == 2 && o->kind == K_ELEM) for (int m = 1; m >= 0; m--) {    /* in the place of an operand that nobody needs any more */
        const tensor_t *const x = o->in[m] < 0 ? 0 : &t_[o->in[m]];
        block_t *r;
        if (!x || x->last != k || x->lrow != t->lrow || (x->made == k - 1 && x->made >= i && (x->store || !x->dead))) continue;
        r = &b_[root(x->block)];
        for (int e = 0; e < C; e++) r->lo[e] = MIN(r->lo[e], b->lo[e]), r->hi[e] = MAX(r->hi[e], b->hi[e]);
        r->to = MAX(r->to, to), b->root = (int)(r - b_);
        break;
      }
    }
  }
  for (int k = 0; k < nb_; k++) if (b_[k].root == k) {
    block_t *const b = &b_[k];
    int at = n++, rows = 0;
    if (b->row) { for (int e = 0; e < C; e++) rows = MAX(rows, b->hi[e] - b->lo[e]); b->size = (uint32_t)rows * b->row; }
    b->size = b->size + 63 & ~63u;
    if (b->size > space) return k;
    while (at && b_[order[at - 1]].size < b->size) order[at] = order[at - 1], at--;
    order[at] = (short)k;
  }
  for (int k = 0; k < n; k++) {                          /* largest first, each at the lowest free address */
    block_t *const b = &b_[order[k]];
    int moved = 1;
    b->at = 0;
    while (moved) {
      moved = 0;
      for (int m = 0; m < k; m++) {
        const block_t *const o = &b_[order[m]];
        if (o->from <= b->to && b->from <= o->to && o->at < b->at + b->size && b->at < o->at + o->size) b->at = o->at + o->size, moved = 1;
      }
    }
    if (b->at + b->size > space) return order[k];
  }
  return -1;
}
/* Make the run fit by cutting large tensors between two operators into strips. 0: not possible */
static int fit(int i, int j) {
  for (int bad; (bad = plan(i, j)) >= 0;) {
    const int from = b_[bad].from, to = b_[bad].to;
    tensor_t *best = 0;
    uint32_t size = 0;
    for (int k = i; k < j - 1; k++) {
      tensor_t *const t = &t_[q_[k].out];
      if (t->made + 1 < from || t->made > to || !cuttable(t, i, j) || t_[q_[k + 1].out].strips > 1 || t->strips >= 24) continue;
      if (b_[t->block].size > size) size = b_[t->block].size, best = t;
    }
    if (!best) return 0;
    best->strips += 1 + best->strips / 4;
  }
  return 1;
}
static void fresh_run(int i, int j) {
  for (int k = i; k < j; k++) { q_[k].ahead = 0; for (int s = 0; s < 3; s++) { const int x = s < 2 ? q_[k].in[s] : q_[k].out; if (x >= 0) t_[x].strips = 1; } }
}

/* ---- commands ---- */
static uint32_t local_row(const tensor_t *t, int e, int r) { return t->at + (uint32_t)(r - t->base[e]) * t->lrow; }
static void border(const tensor_t *t, int e, int *x, int *y) {           /* the others need rows .. x and y .. of what engine e owns */
  const int a = own(t->h, e), b = own(t->h, e + 1);
  *x = a, *y = b;
  if (!t->halo) return;
  for (int k = 0; k < (int)hw_.cores; k++) if (k != e && t->hi[k] > t->lo[k] && t->lo[k] < b && t->hi[k] > a) {
    if (k < e) *x = MAX(*x, MIN(t->hi[k], b)); else *y = MIN(*y, MAX(t->lo[k], a));
  }
  if (*x >= *y) *x = b, *y = b;
}
static void store_rows(const tensor_t *t, int e, int a, int b) {
  if (b > a) move(COP_STORE, 1u << e, t->p + (size_t)a * t->row, local_row(t, e, a), (uint32_t)(b - a) * t->row, 1, 0, 0);
}
/* early: only if nothing has to end before */
static int in_the_way(uint32_t cores, uint32_t at, uint32_t n) {
  const span_t s = {at, at + n};
  for (uint32_t e = 0; e < hw_.cores; e++) if (cores >> e & 1) {
    if (hits_any(s, &busy_store[e]) || busy_load[e].n + 4 > SPANS || busy_xloads + 8 > SPANS) return 1;
    for (int k = 0; k < busy_jobs[e]; k++) {
      const busy_job_t *const j = &busy_job[e][k];
      if (hits(s, j->out) || hits(s, j->early)) return 1;
      for (int m = 0; m < j->nl; m++) if (hits(s, j->late[m])) return 1;
    }
  }
  return 0;
}
static void load_constants(qop_t *o, int early) {
  const uint32_t at = o->wblock < 0 ? 0 : b_[o->wblock].at, all = hw_.all, n = 4 * (uint32_t)o->c.out_c;
  if (o->loaded || o->wblock < 0 || (early && in_the_way(all, at, o->wbytes + o->pbytes))) return;
  o->loaded = 1;
  if (o->kind != K_WINDOW) { move(COP_LOAD, all, o->table ? (const int8_t *)o->table : o->a.b, at, o->wbytes, 1, 0, 0); return; }
  if (o->wbytes) move(COP_LOAD, all, o->c.weights, at, (uint32_t)(o->c.k_h * o->c.k_w * o->c.in_c) * (o->mode == M_CONV ? (uint32_t)o->c.out_c : 1), 1, 0, 0);
  if (o->c.bias) move(COP_LOAD, all, (const int8_t *)o->c.bias, at + o->wbytes, n, 1, 0, 0);
  if (o->c.mult) move(COP_LOAD, all, (const int8_t *)o->c.mult, at + o->wbytes + n, n, 1, 0, 0), move(COP_LOAD, all, (const int8_t *)o->c.shift, at + o->wbytes + 2 * n, n, 1, 0, 0);
}
static void load_input(const qop_t *o, tensor_t *t, int i, int early) {  /* made before the run: from DRAM */
  if (t->made >= i || t->loaded) return;
  if (early) for (int e = 0; e < (int)hw_.cores; e++) if (t->hi[e] > t->lo[e]) {
    if (in_the_way(1u << e, local_row(t, e, t->lo[e]), (uint32_t)(t->hi[e] - t->lo[e]) * t->lrow) || xhits(t->p, t->p + t->bytes, busy_xstore, busy_xstores)) return;
  }
  t->loaded = 1;
  for (int e = 0; e < (int)hw_.cores; e++) if (t->hi[e] > t->lo[e]) {
    const uint32_t rows = (uint32_t)(t->hi[e] - t->lo[e]), at = local_row(t, e, t->lo[e]), right = t->lrow - t->row - t->side, one = t->lrow == t->row;
    move(COP_LOAD, 1u << e, t->p + (size_t)t->lo[e] * t->row, at + t->side, one ? rows * t->row : t->row, one ? 1 : rows, one ? 0 : (int32_t)t->row, one ? 0 : t->lrow);
    if (t->side) move(COP_LOAD, 1u << e, constant((int8_t)-o->c.in_off), at, t->side, rows, 0, t->lrow);
    if (right) move(COP_LOAD, 1u << e, constant((int8_t)-o->c.in_off), at + t->side + t->row, right, rows, 0, t->lrow);
  }
}
static void load_halo(tensor_t *t, int i) {
  if (t->made < i || !t->halo || t->loaded) return;
  t->loaded = 1;
  for (int e = 0; e < (int)hw_.cores; e++) {
    const int a = own(t->h, e), b = own(t->h, e + 1);
    if (t->hi[e] <= t->lo[e]) continue;
    if (t->lo[e] < a) move(COP_LOAD, 1u << e, t->p + (size_t)t->lo[e] * t->row, local_row(t, e, t->lo[e]), (uint32_t)(MIN(a, t->hi[e]) - t->lo[e]) * t->row, 1, 0, 0);
    if (t->hi[e] > b) move(COP_LOAD, 1u << e, t->p + (size_t)MAX(b, t->lo[e]) * t->row, local_row(t, e, MAX(b, t->lo[e])), (uint32_t)(t->hi[e] - MAX(b, t->lo[e])) * t->row, 1, 0, 0);
  }
}

/* The rows y0[e] .. y1[e] of the output; kept: engines that still have the constants, from the job before */
static uint32_t job_elem(const qop_t *o, const int *y0, const int *y1, uint32_t kept, uint32_t all) {
  const tensor_t *const in = &t_[o->in[0]], *const in2 = o->in[1] < 0 ? 0 : &t_[o->in[1]], *const out = &t_[o->out];
  const npu_add_t *const a = &o->a;
  const uint32_t w = o->wblock < 0 ? 0 : b_[o->wblock].at, cycle = o->period ? repeat(o->period, o->slopes) : 0;
  busy_job_t j[MAX_CORES];
  uint32_t longest = 0, part;
  for (uint32_t e = 0; e < hw_.cores; e++) if (all >> e & 1) longest = MAX(longest, (uint32_t)(y1[e] - y0[e]) * out->row);
  part = o->period && !cycle ? (uint32_t)(o->slopes / o->period * o->period) : longest;
  for (uint32_t at = 0; at < longest; at += part) {
    uint32_t now = 0;
    for (uint32_t e = 0; e < hw_.cores; e++) if (all >> e & 1 && at < (uint32_t)(y1[e] - y0[e]) * out->row) now |= 1u << e;
    room(12 * hw_.cores + 64);
    for (int k = 0; k < 2; k++) {                        /* engines that keep their tables, and the others */
      const uint32_t m = now & (k ? ~kept : kept);
      if (m) reg(m, R_OP, M_ADD | o->flags | (cycle ? F_WRAP : 0) | (k ? 0 : F_KEEP));
    }
    if (cycle) reg(now, R_ROWSTEP, cycle);
    reg(now, R_WGT, w), reg(now, R_OFFS, offs(0, a->out_off)), reg(now, R_ACT, act(a->act_min, a->act_max));
    reg(now, R_QMULT, (uint32_t)a->out_mult), reg(now, R_QSHIFT, (uint32_t)a->out_shift & 63);
    reg(now, R_T1MULT, (uint32_t)a->a_mult), reg(now, R_T2MULT, (uint32_t)a->b_mult);
    reg(now, R_T1CFG, (uint32_t)a->left_shift << 24 | ((uint32_t)a->a_shift & 63) << 16 | ((uint32_t)a->a_off & 511));
    reg(now, R_T2CFG, ((uint32_t)a->b_shift & 63) << 16 | ((uint32_t)a->b_off & 511));
    for (uint32_t e = 0; e < hw_.cores; e++) if (now >> e & 1) {
      const uint32_t me = 1u << e, n = MIN((uint32_t)(y1[e] - y0[e]) * out->row - at, part);
      const uint32_t x = local_row(in, (int)e, y0[e]) + at, y = o->period ? w : in2 ? local_row(in2, (int)e, y0[e]) + at : x, z = local_row(out, (int)e, y0[e]) + at;
      reg(me, R_IN, x), reg(me, R_IN2, y), reg(me, R_OUT, z), reg(me, R_LEN, n);
      j[e] = (busy_job_t){.early = o->table && !(kept >> e & 1) ? (span_t){w, w + 1024} : (span_t){0, 0}, .late = {{x, x + n}, {y, y + (cycle ? cycle : n)}}, .out = {z, z + n}, .nl = 2};
    }
    start_job(now, j), kept |= now;
  }
  return kept;
}
static void job_widen(const qop_t *o, const int *y0, const int *y1, uint32_t all) {
  const tensor_t *const in = &t_[o->in[0]], *const out = &t_[o->out];
  const uint32_t ic = (uint32_t)o->c.in_c, oc = (uint32_t)o->c.out_c;
  busy_job_t j[MAX_CORES];
  for (int fill = 1; fill >= 0; fill--) {
    room(12 * hw_.cores + 64);
    reg(all, R_OP, M_COPY | (fill ? F_FILL | (uint32_t)(o->c.act_min & 255) << 8 : 0));
    reg(all, R_LEN, fill ? oc - ic : ic), reg(all, R_COLSTEP, fill ? 0 : ic), reg(all, R_OUTPIX, oc);
    for (uint32_t e = 0; e < hw_.cores; e++) if (all >> e & 1) {
      const uint32_t me = 1u << e, rows = (uint32_t)(y1[e] - y0[e]), x = local_row(in, (int)e, y0[e]), z = local_row(out, (int)e, y0[e]);
      reg(me, R_IN, x), reg(me, R_OUT, z + (fill ? ic : 0)), reg(me, R_OUT_HW, hw((int)rows, (int)(out->row / oc)));
      j[e] = (busy_job_t){.late = {{x, fill ? x : x + rows * in->row}}, .out = {z, z + rows * out->row}, .nl = 1};
    }
    start_job(all, j);
  }
}
/* Output rows and columns that agree modulo the factor share their four weights: one job for each such group. Rows and columns outside the
 * centres of the first and the last input pixel repeat these: jobs of their own. */
static void job_resize(const qop_t *o, const int *y0, const int *y1, uint32_t all) {
  const tensor_t *const in = &t_[o->in[0]], *const out = &t_[o->out];
  const npu_conv_t *const c = &o->c;
  const int sy = c->up_h, sx = c->up_w, half = c->dil_h, h = c->in_h, w = c->in_w, ch = c->in_c;
  const uint32_t table = b_[o->wblock].at;
  for (int p = 0; p < sy; p++) for (int part = 0; part < 3; part++) {    /* rows above, inside, below */
    int first[MAX_CORES], rows[MAX_CORES] = {0};
    uint32_t now = 0;
    for (int e = 0; e < (int)hw_.cores; e++) if (all >> e & 1) for (int y = y0[e] + ((p - y0[e]) % sy + sy) % sy; y < y1[e]; y += sy) {
      const int v = between(y, sy, half).whole;
      if ((v < 0 ? 0 : v < h - 1 ? 1 : 2) != part) continue;
      if (!rows[e]++) first[e] = y;
      now |= 1u << e;
    }
    if (now) for (int g = 0; g < 2 * sx; g++) {          /* for each phase the columns inside, then the one at the edge */
      const at_t u = between(g / 2, sx, half);
      const int one = g & 1, x = one ? u.whole < 0 ? g / 2 : g / 2 + (w - 1) * sx : u.whole < 0 ? g / 2 + sx : g / 2, col = one && u.whole >= 0 ? w - 1 : 0, kw = one ? 1 : 2;
      if (!one && w == 1) continue;
      for (int f = 0; f < ch; f += MAX_OC) {
        busy_job_t j[MAX_CORES];
        room(16 * hw_.cores + 64);
        reg(now, R_OP, M_DW | F_SHARE | F_PLAIN | F_UNI | F_BIAS_NULL), reg(now, R_OFFS, 0), reg(now, R_ACT, act(-128, 127));
        reg(now, R_QMULT, 1u << 30), reg(now, R_QSHIFT, (uint32_t)c->u_shift & 63), reg(now, R_IN_HW, hw(MAX_DIM, MAX_DIM)), reg(now, R_PAD, 0);
        reg(now, R_ROWSTEP, in->lrow), reg(now, R_COLSTEP, (uint32_t)ch), reg(now, R_KSTEP, (uint32_t)ch), reg(now, R_DIL, hw(1, 1));
        reg(now, R_OUTPIX, (uint32_t)(sx * ch)), reg(now, R_OUTROW, (uint32_t)sy * out->lrow), reg(now, R_CH, hw(ch, MIN(ch - f, MAX_OC)));
        reg(now, R_KERNEL, 2u << 24 | (uint32_t)kw << 16 | 1u << 8 | 1), reg(now, R_FBYTES, (uint32_t)(2 * kw * ch)), reg(now, R_ROW, part == 1 ? in->lrow : 0);
        reg(now, R_WGT, table + (uint32_t)(p * (sx + 1) + (one ? sx : g / 2)) * 32);
        for (int e = 0; e < (int)hw_.cores; e++) if (now >> e & 1) {
          const uint32_t me = 1u << e, a = local_row(in, e, in->lo[e]), z = local_row(out, e, y0[e]);
          reg(me, R_IN, local_row(in, e, MAX(between(first[e], sy, half).whole, 0)) + (uint32_t)(col * ch + f)), reg(me, R_OUT, local_row(out, e, first[e]) + (uint32_t)(x * ch + f));
          reg(me, R_OUT_HW, hw(rows[e], one ? 1 : w - 1));
          j[e] = (busy_job_t){.early = {table, table + o->wbytes}, .late = {{a, a + (uint32_t)(in->hi[e] - in->lo[e]) * in->lrow}}, .out = {z, z + (uint32_t)(y1[e] - y0[e]) * out->lrow}, .nl = 1};
        }
        start_job(now, j);
      }
    }
  }
}
static uint32_t job(const qop_t *o, const int *y0, const int *y1, uint32_t kept) {
  const tensor_t *const in = &t_[o->in[0]], *const out = &t_[o->out];
  const npu_conv_t *const c = &o->c;
  const uint32_t w = o->wblock < 0 ? 0 : b_[o->wblock].at;
  busy_job_t j[MAX_CORES];
  uint32_t all = 0;
  for (uint32_t e = 0; e < hw_.cores; e++) if (y1[e] > y0[e]) all |= 1u << e;
  if (!all) return kept;
  if (o->kind == K_ELEM) return job_elem(o, y0, y1, kept, all);
  if (o->kind == K_WIDEN) return job_widen(o, y0, y1, all), 0;
  if (o->kind == K_RESIZE) return job_resize(o, y0, y1, all), 0;
  for (uint32_t ch = 0; ch < (uint32_t)c->out_c; ch += o->step) {
    const int conv = o->mode == M_CONV, pool = o->mode == M_POOL, one = whole(o), pad_l = o->fold ? 0 : c->pad_l;
    const uint32_t n = MIN((uint32_t)c->out_c - ch, o->step), fbytes = (uint32_t)(c->k_h * c->k_w * c->in_c), row = in->lrow, p = w + o->wbytes, k4 = 4 * (uint32_t)c->out_c;
    const uint32_t wgt = w + ch * (conv ? fbytes : 1);
    room(24 * hw_.cores + 64);
    for (int k = 0; k < 2; k++) {
      const uint32_t m = all & (k ? (one ? ~kept : ~0u) : (one ? kept : 0));
      if (m) reg(m, R_OP, (uint32_t)o->mode | o->flags | (k || pool ? 0 : F_KEEP));
    }
    reg(all, R_KERNEL, (uint32_t)c->k_h << 24 | (o->fold ? 1 : (uint32_t)c->k_w) << 16 | (uint32_t)c->s_h << 8 | (uint32_t)(o->fold ? 1 : c->s_w));
    reg(all, R_ROWSTEP, row * (uint32_t)c->s_h), reg(all, R_COLSTEP, (uint32_t)(c->s_w * c->in_c));
    reg(all, R_DIL, hw(MAX(c->dil_h, 1), MAX(c->dil_w, 1))), reg(all, R_ROW, (uint32_t)MAX(c->dil_h, 1) * row), reg(all, R_KSTEP, (uint32_t)(MAX(c->dil_w, 1) * c->in_c));
    reg(all, R_OUTPIX, (uint32_t)c->out_c), reg(all, R_OUTROW, out->lrow), reg(all, R_FBYTES, fbytes), reg(all, R_CH, hw(o->fold ? c->k_w * c->in_c : c->in_c, (int)n));
    reg(all, R_OFFS, pool ? 0 : offs(c->in_off, c->out_off)), reg(all, R_ACT, act(c->act_min, c->act_max));
    reg(all, R_QMULT, pool ? 1u << 30 : (uint32_t)c->u_mult), reg(all, R_QSHIFT, pool ? 1 : (uint32_t)c->u_shift & 63);
    reg(all, R_WGT, wgt), reg(all, R_BIAS, p + 4 * ch), reg(all, R_MULT, p + k4 + 4 * ch), reg(all, R_SHIFT, p + 2 * k4 + 4 * ch);
    for (uint32_t e = 0; e < hw_.cores; e++) if (all >> e & 1) {
      const uint32_t me = 1u << e, z = local_row(out, (int)e, y0[e]), x = local_row(in, (int)e, 0);
      const int top = y0[e] * c->s_h - c->pad_t, a = MAX(top, 0), b = MIN((y1[e] - 1) * c->s_h - c->pad_t + (c->k_h - 1) * MAX(c->dil_h, 1) + 1, c->in_h);
      reg(me, R_IN, x + (uint32_t)top * row - (uint32_t)(pad_l * c->in_c) + (conv ? 0 : ch));
      reg(me, R_IN_HW, hw(MAX(c->in_h - a, 0), o->fold ? MAX_DIM : c->in_w)), reg(me, R_PAD, hw(a - top, pad_l));
      reg(me, R_OUT, z + ch), reg(me, R_OUT_HW, hw(y1[e] - y0[e], c->out_w));
      j[e] = (busy_job_t){.early = pool || (one && kept >> e & 1) ? (span_t){0, 0} : (span_t){w, p + o->pbytes}, .late = {{x + (uint32_t)a * row, x + (uint32_t)MAX(b, a) * row}},
                          .out = {z, z + (uint32_t)(y1[e] - y0[e]) * out->lrow}, .nl = 1};
    }
    start_job(all, j);
  }
  return kept | all;
}
static void stores(tensor_t *t, int what) {              /* 1: rows that other engines need, 2: the others */
  if (what & ~t->stored & 1 && t->halo) for (int e = 0, x, y; e < (int)hw_.cores; e++) border(t, e, &x, &y), store_rows(t, e, own(t->h, e), x), store_rows(t, e, y, own(t->h, e + 1));
  if (what & ~t->stored & 2 && t->store) for (int e = 0, x, y; e < (int)hw_.cores; e++) border(t, e, &x, &y), store_rows(t, e, x, y);
  t->stored |= what;
}
static void emit(int i, int j) {
  for (int k = i; k < j; k++) for (int s = 0; s < 3; s++) {
    const int x = s < 2 ? q_[k].in[s] : q_[k].out;
    tensor_t *const t = x < 0 ? 0 : &t_[x];
    const block_t *b;
    if (!t) continue;
    b = &b_[root(t->block)], t->at = b->at;
    for (int e = 0; e < MAX_CORES; e++) t->base[e] = b->lo[e];
    q_[k].loaded = 0, t->loaded = t->stored = 0;
    if (s == 2 && (!t->dead || t->last >= j)) t->store = 1;
  }
  for (int k = i; k < j; k++) {
    qop_t *o = &q_[k];
    tensor_t *out = &t_[o->out];
    int x[MAX_CORES], y[MAX_CORES];
    const int last = k > i ? q_[k - 1].out : -1;         /* what may still have to be stored */
    TRACE(k, 0);
    npu_fuse_stats.strips += out->strips > 1, npu_fuse_stats.wide += (uint32_t)out->wide, npu_fuse_stats.halo += (uint32_t)out->halo, npu_fuse_stats.folded += (uint32_t)o->fold;
    load_constants(o, 0);
    for (int s = 0; s < 2; s++) if (o->in[s] >= 0) load_input(o, &t_[o->in[s]], i, 0), load_halo(&t_[o->in[s]], i);
    TRACE(k, 1);
    if (out->strips > 1) {                               /* this operator and the next one in turns */
      qop_t *const o2 = o + 1;
      const int cuts = out->strips;
      load_constants(o2, 0);
      for (int q = 0; q < cuts; q++) {
        int a[MAX_CORES] = {0}, b[MAX_CORES] = {0};
        for (int e = 0; e < (int)hw_.cores; e++) strip(out, e, q, &x[e], &y[e], &a[e], &b[e]), out->base[e] = a[e];
        job(o, a, b, 0), job(o2, x, y, 0);
        if (last >= 0) stores(&t_[last], 2);
      }
      k++, o = o2, out = &t_[o->out];
    } else if (out->halo && whole(o)) {
      uint32_t kept = 0;
      int a[MAX_CORES], b[MAX_CORES];
      for (int e = 0; e < (int)hw_.cores; e++) a[e] = own(out->h, e), b[e] = own(out->h, e + 1), border(out, e, &x[e], &y[e]);
      kept = job(o, a, x, kept), kept = job(o, y, b, kept);              /* first what the others are waiting for */
      job(o, x, y, kept);
    } else job(o, out->from, out->to, 0);
    TRACE(k, 2);
    if (last >= 0 && overlap(t_[last].p, t_[last].bytes, out->p, out->bytes)) stores(&t_[last], 2);          /* stores are done in this order */
    stores(out, 1);
    if (last >= 0) stores(&t_[last], 2);
    TRACE(k, 3);
    for (int m = k + 1; m < j && m <= k + 3; m++) if (m - q_[m].ahead <= k) {
      load_constants(&q_[m], 1);
      for (int s = 0; s < 2; s++) if (q_[m].in[s] >= 0) load_input(&q_[m], &t_[q_[m].in[s]], i, 1);
    }
  }
  stores(&t_[q_[j - 1].out], 2);
}

/* ---- running the queue ---- */
static void single(const qop_t *o) {                     /* as if there were no queue */
  if (o->kind == K_WINDOW) { if (window(&o->c, o->mode, 0)) failed = 1; }
  else if (o->kind == K_ELEM) { if (elementwise(&o->a, o->flags, o->table, o->period, o->slopes)) failed = 1; }
  else if (o->kind == K_RESIZE) failed = 1;              /* cannot happen: it always makes a run, npu_enlarge() has checked that it fits */
  else {
    const npu_conv_t *const c = &o->c;
    if (npu_fill(c->out + c->in_c, (int8_t)c->act_min, c->out_c - c->in_c, c->in_w, c->out_c) || npu_copy(c->in, c->out, c->in_c, c->in_w, c->in_c, c->out_c)) failed = 1;
  }
}
static int able(int k, int i) {                          /* may be part of a run that begins with i */
  const qop_t *const o = &q_[k];
  for (int s = 0; s < 2; s++) if (o->in[s] >= 0 && (!t_[o->in[s]].h || !t_[o->in[s]].row || t_[o->in[s]].after >= i)) return 0;
  if (o->kind == K_RESIZE) return 1;
  return !o->alone && t_[o->out].h && cores_with_rows(t_[o->out].h) > (int)hw_.cores / 2 && !(o->period && t_[o->out].row % (uint32_t)o->period);
}
static int independent(const qop_t *a, const qop_t *b) {  /* b, the operator after a, may as well be first */
  const tensor_t *const x = &t_[a->out], *const y = &t_[b->out];
  if (overlap(x->p, x->bytes, y->p, y->bytes)) return 0;
  for (int s = 0; s < 2; s++) {
    const tensor_t *const u = a->in[s] < 0 ? 0 : &t_[a->in[s]], *const v = b->in[s] < 0 ? 0 : &t_[b->in[s]];
    if ((u && overlap(u->p, u->bytes, y->p, y->bytes)) || (v && overlap(v->p, v->bytes, x->p, x->bytes))) return 0;
  }
  return 1;
}
static void exchange(int k) {                            /* operators k and k + 1 */
  const qop_t o = q_[k];
  q_[k] = q_[k + 1], q_[k + 1] = o;
  for (int i = 0; i < nt_; i++) {
    tensor_t *const t = &t_[i];
    if (t->made == k || t->made == k + 1) t->made = 2 * k + 1 - t->made;
    if (t->after >= 0) t->after = written_by(t);          /* tensors are in the order of the program, so those before have their new places */
    if (t->first != k && t->first != k + 1 && t->last != k && t->last != k + 1) continue;
    t->first = MAX_Q, t->last = -1;
    for (int m = 0; m < nq_; m++) if (q_[m].in[0] == i || q_[m].in[1] == i) t->first = MIN(t->first, m), t->last = m;
  }
}
static void postpone(void) {                             /* large results: just before they are read, they take less room then */
  for (int k = nq_ - 1; k-- > 0;) for (int m = k; m + 1 < nq_; m++) {
    const tensor_t *const z = &t_[q_[m].out];
    uint32_t held = 0;
    for (int s = 0; s < 2; s++) if (q_[m].in[s] >= 0 && t_[q_[m].in[s]].last == m) held += t_[q_[m].in[s]].bytes;
    if (z->first <= m + 1 || z->first >= MAX_Q || z->bytes <= held || !independent(&q_[m], &q_[m + 1])) break;
    exchange(m), npu_fuse_stats.postponed++;
  }
}
/* ---- the same queue again ---- */
static uint64_t sum_[2];
static void sum(uint64_t v) {
  for (int i = 0; i < 2; i++) sum_[i] = (sum_[i] ^ v) * (i ? 0x9e3779b97f4a7c15ull : 0xff51afd7ed558ccdull), sum_[i] ^= sum_[i] >> 32;
}
static void sum_words(const void *p, uint32_t bytes) {   /* bytes: a multiple of 4 */
  for (uint32_t i = 0; i < bytes; i += 4) { uint32_t v; __builtin_memcpy(&v, (const char *)p + i, 4), sum(v); }
}
_Static_assert(sizeof(npu_conv_t) == 6 * sizeof(void *) + 28 * sizeof(int), "npu_conv_t has padding: its bytes cannot be compared");
/* Everything the command lists depend on. Tables and slopes are in tables_ and slopes_, so only their places matter. */
static void signature(void) {
  sum_[0] = 1, sum_[1] = 2;
  sum(cop_local), sum(cop_part), sum(cop_side), sum(hw_.local), sum(pin_.n), sum((uintptr_t)pin_.p), sum((uint64_t)nq_ << 32 | (uint32_t)nt_);
  for (int k = 0; k < nq_; k++) {
    const qop_t *const o = &q_[k];
    sum((uint64_t)o->kind << 32 | (uint32_t)o->mode), sum((uint64_t)(uint32_t)o->in[0] << 32 | (uint32_t)o->in[1]), sum((uint64_t)(uint32_t)o->out << 32 | (uint32_t)o->alone);
    sum((uint64_t)o->period << 32 | (uint32_t)o->slopes), sum(o->flags), sum((uintptr_t)o->table);
    sum_words(&o->c, sizeof o->c), sum_words(&o->a, __builtin_offsetof(npu_add_t, act_max) + 4);
  }
  for (int i = 0; i < nt_; i++) {
    const tensor_t *const t = &t_[i];
    sum((uintptr_t)t->p), sum((uint64_t)t->bytes << 32 | t->row), sum((uint64_t)t->h << 32 | (uint32_t)t->made), sum((uint64_t)t->first << 32 | (uint32_t)t->last);
    sum((uint64_t)(uint32_t)t->after << 32 | (uint32_t)(t->dead << 1 | t->store));
  }
}
void npu_replay(uint64_t *memory, uint32_t n) { npu_sync(), kept_.p = memory, kept_.size = memory ? n & ~7u : 0, kept_.used = 0, kept_.state = KEEP_OFF; }
uint32_t npu_record(uint64_t *memory, uint32_t n) {
  static struct kept saved;
  uint32_t used = 0;
  if (memory) {
    npu_fuse(0), npu_sync(), saved = kept_;
    kept_ = (struct kept){memory, n & ~7u, 0, KEPT_HEAD, n < KEPT_HEAD ? KEEP_FULL : KEEP_ON};
    if (kept_.state == KEEP_ON) memory[3] = 0;
    return 0;
  }
  flush();
  if (kept_.state == KEEP_ON && !failed) used = kept_.at;
  return kept_ = saved, used;
}
int npu_repeat(const uint64_t *memory) { return npu_sync() ? -1 : send_kept(memory, 1); }
static void empty_queue(void) { nq_ = nt_ = n_tables = n_slopes = 0; }
static void drop_queue(void) { empty_queue(), running = 0, kept_.state = KEEP_OFF; }     /* npu_recover() */
static int replay(void) {                                /* 1: done */
  uint32_t at = 0;
  flush(), signature();
  while (at < kept_.used && (kept_.p[at] != sum_[0] || kept_.p[at + 1] != sum_[1])) at += (uint32_t)kept_.p[at + 2];
  if (at < kept_.used) {
    send_kept(kept_.p + at, 0);
    return npu_fuse_stats.replayed++, empty_queue(), 1;
  }
  kept_.state = kept_.used + KEPT_HEAD <= kept_.size ? KEEP_ON : KEEP_FULL, kept_.at = kept_.used + KEPT_HEAD;
  if (kept_.state == KEEP_ON) kept_.p[kept_.used] = sum_[0], kept_.p[kept_.used + 1] = sum_[1], kept_.p[kept_.used + 3] = 0;
  return 0;
}
static void run_queue(void) {
  const int more = batching;
  if (failed) { empty_queue(); return; }
  running = batching = 1;
  if (kept_.p && replay()) { batching = more, running = 0; return; }
  postpone();
  for (int pass = 0; pass < 2; pass++) for (int k = nq_; k-- > 0;) {     /* rows of element-wise operators: those of the tensors around them */
    const qop_t *const o = &q_[k];
    tensor_t *const z = &t_[o->out];
    if (o->kind == K_WINDOW || o->kind == K_RESIZE) continue;
    for (int s = 0; s < 2; s++) if (o->in[s] >= 0) {
      tensor_t *const x = &t_[o->in[s]];
      const uint32_t ic = o->kind == K_WIDEN ? (uint32_t)o->c.in_c : 1, oc = o->kind == K_WIDEN ? (uint32_t)o->c.out_c : 1;
      if (z->h && !x->h && z->row % oc == 0) x->h = z->h, x->row = z->row / oc * ic;
      if (x->h && !z->h && x->row % ic == 0) z->h = x->h, z->row = x->row / ic * oc;
    }
  }
  for (int k = 0; k < nq_; k++) {                        /* an operand with other rows */
    qop_t *const o = &q_[k];
    if (o->kind == K_ELEM || o->kind == K_WIDEN) for (int s = 0; s < 2; s++) if (o->in[s] >= 0 && t_[o->in[s]].h != t_[o->out].h) o->alone = 1;
  }
  for (int i = 0, j, unknown = 1; i < nq_; i = j) {
    int bad;
    j = i;
    fresh_run(i, nq_);
    for (int k = i + 1; k <= nq_ && k - j <= 2 && able(k - 1, i); k++) if (fit(i, k)) j = k;               /* a large tensor may fit once its reader is there too */
    while (j > i && (fresh_run(i, j), !fit(i, j))) j--;
    if (j - i < (q_[i].kind == K_RESIZE ? 1 : 2)) {      /* its result is needed in DRAM, as are those of the operators before */
      TRACE(i, 4), single(&q_[i]), unknown = 1, npu_fuse_stats.single++, j = i + 1;
      continue;
    }
    for (int k = i; k < j; k++) q_[k].ahead = 2;
    while ((bad = plan(i, j)) >= 0) {                    /* less early where there is no room */
      const int from = b_[bad].from, to = b_[bad].to;
      int less = 0;
      for (int k = i; k < j; k++) if (q_[k].ahead && k - q_[k].ahead <= to && k >= from) q_[k].ahead--, less = 1;
      if (!less) for (int k = i; k < j; k++) q_[k].ahead = 0;
    }
    if (unknown) begin(), idle_all(), unknown = 0;
    emit(i, j), npu_fuse_stats.runs++, npu_fuse_stats.fused += (uint32_t)(j - i);
  }
  if (kept_.p) {
    flush();
    if (kept_.state == KEEP_ON && !failed) kept_.p[kept_.used + 2] = kept_.at - kept_.used, kept_.used = kept_.at;
    if (kept_.state == KEEP_FULL) kept_.used = 0;        /* begin again */
    kept_.state = KEEP_OFF;
  }
  empty_queue();
  batching = more, running = 0;
}
