/*
 * MTCNN face detection on NVDLA nv_small. Mirrors tools/model/mtcnn_ref.py.
 * SPDX-License-Identifier: Apache-2.0
 *
 *   frame (RGB, tensor memory)
 *     -> image pyramid: bilinear resize straight into the P-Net input tensor
 *        (FEATURE_X8, transposed, pixel-128)                         [CPU]
 *     -> P-Net per scale                                              [NVDLA]
 *     -> candidate boxes, NMS, box regression                         [CPU]
 *     -> R-Net per candidate (24x24 crop)                             [NVDLA]
 *     -> O-Net per candidate (48x48 crop) + 5 landmarks               [NVDLA]
 */
#include "mtcnn.h"

#include <math.h>
#include <string.h>

#include "dla_nets.h"
#include "nvdla_bm.h"
#include "nvdla_bm_hal.h"

/* ------------------------------------------------------------------------ */
/* virtual source image: window [oy,oy+vh) x [ox,ox+vw) of the frame, zero   */
/* outside the frame (== the zero-padded crop of detect_face.m)              */
/* ------------------------------------------------------------------------ */
typedef struct {
  const uint8_t *frame;
  int fh, fw;
  int oy, ox, vh, vw;
} src_t;

static inline int src_px(const src_t *s, int y, int x, int c) {
  int fy = s->oy + y, fx = s->ox + x;
  if (fy < 0 || fx < 0 || fy >= s->fh || fx >= s->fw) return 0;
  return s->frame[(fy * s->fw + fx) * 3 + c];
}

#define MAX_RESIZE 128 /* largest output side (P-Net scale 0 is 96) */

typedef struct {
  int16_t i0, i1;
  uint8_t w; /* Q8 weight of i1 */
} tap_t;

/* same integer arithmetic as mtcnn_ref.resize_bilinear_u8 */
static void make_taps(tap_t *t, int in, int out) {
  uint32_t s_q16 = ((uint32_t)in << 16) / (uint32_t)out;
  for (int o = 0; o < out; o++) {
    int64_t f = (((int64_t)(2 * o + 1) * s_q16) >> 1) - (1 << 15);
    if (f < 0) f = 0;
    int i0 = (int)(f >> 16);
    t[o].w = (uint8_t)((f >> 8) & 0xFF);
    t[o].i1 = (int16_t)(i0 + 1 < in ? i0 + 1 : in - 1);
    t[o].i0 = (int16_t)(i0 < in ? i0 : in - 1);
  }
}

/* Resize the virtual source to oh x ow and write it, transposed, into the
 * FEATURE_X8 input tensor `t` (t->h == ow, t->w == oh), value = pixel - 128. */
static void resize_to_tensor(const src_t *s, int oh, int ow, const nvdla_tensor_t *t) {
  static tap_t ty[MAX_RESIZE], tx[MAX_RESIZE];
  static uint32_t line[2 * MAX_RESIZE];
  make_taps(ty, s->vh, oh);
  make_taps(tx, s->vw, ow);
  for (int x = 0; x < ow; x++) {      /* tensor row  = image column */
    const tap_t *a = &tx[x];
    for (int y = 0; y < oh; y++) {    /* tensor col  = image row    */
      const tap_t *b = &ty[y];
      uint32_t v = 0;
      for (int c = 0; c < 3; c++) {
        int p00 = src_px(s, b->i0, a->i0, c), p01 = src_px(s, b->i0, a->i1, c);
        int p10 = src_px(s, b->i1, a->i0, c), p11 = src_px(s, b->i1, a->i1, c);
        int top = p00 * (256 - a->w) + p01 * a->w;
        int bot = p10 * (256 - a->w) + p11 * a->w;
        int px = (top * (256 - b->w) + bot * b->w + (1 << 15)) >> 16;
        v |= (uint32_t)(uint8_t)(px - 128) << (8 * c);
      }
      line[2 * y] = v;
      line[2 * y + 1] = 0;
    }
    nvdla_hal_mem_write(t->addr + (uint32_t)x * t->line_stride, line, (uint32_t)oh * 8u);
  }
}

/* ------------------------------------------------------------------------ */
/* boxes                                                                      */
/* ------------------------------------------------------------------------ */
static float sigmoidf(float d) { return 1.0f / (1.0f + expf(-d)); }

static float iou(const mtcnn_box_t *a, const mtcnn_box_t *b, int use_min) {
  float xx1 = a->x1 > b->x1 ? a->x1 : b->x1, yy1 = a->y1 > b->y1 ? a->y1 : b->y1;
  float xx2 = a->x2 < b->x2 ? a->x2 : b->x2, yy2 = a->y2 < b->y2 ? a->y2 : b->y2;
  float w = xx2 - xx1 + 1, h = yy2 - yy1 + 1;
  if (w <= 0 || h <= 0) return 0.0f;
  float inter = w * h;
  float aa = (a->x2 - a->x1 + 1) * (a->y2 - a->y1 + 1);
  float ab = (b->x2 - b->x1 + 1) * (b->y2 - b->y1 + 1);
  return use_min ? inter / (aa < ab ? aa : ab) : inter / (aa + ab - inter);
}

/* In-place NMS, same order as mtcnn_ref.nms (stable ascending sort, take last).
 * aux (optional) is permuted together with the boxes. Returns #kept. */
static int nms(mtcnn_box_t *b, int n, float thr, int use_min, float (*aux)[10]) {
  static uint16_t order[MTCNN_MAX_CAND], keep[MTCNN_MAX_CAND];
  static uint8_t dead[MTCNN_MAX_CAND];
  for (int i = 0; i < n; i++) {
    int j = i;
    while (j > 0 && b[order[j - 1]].score > b[i].score) { order[j] = order[j - 1]; j--; }
    order[j] = (uint16_t)i;
    dead[i] = 0;
  }
  int nk = 0;
  for (int k = n - 1; k >= 0; k--) {
    int i = order[k];
    if (dead[i]) continue;
    keep[nk++] = (uint16_t)i;
    for (int m = k - 1; m >= 0; m--) {
      int j = order[m];
      if (!dead[j] && iou(&b[i], &b[j], use_min) > thr) dead[j] = 1;
    }
  }
  static mtcnn_box_t tmp[MTCNN_MAX_CAND];
  static float tmpa[MTCNN_MAX_ONET][10];
  for (int k = 0; k < nk; k++) {
    tmp[k] = b[keep[k]];
    if (aux) memcpy(tmpa[k], aux[keep[k]], sizeof(tmpa[k]));
  }
  memcpy(b, tmp, (size_t)nk * sizeof(*b));
  if (aux) memcpy(aux, tmpa, (size_t)nk * sizeof(tmpa[0]));
  return nk;
}

static void rerec_trunc(mtcnn_box_t *b) {
  float w = b->x2 - b->x1, h = b->y2 - b->y1, l = w > h ? w : h;
  b->x1 = b->x1 + w * 0.5f - l * 0.5f;
  b->y1 = b->y1 + h * 0.5f - l * 0.5f;
  b->x2 = b->x1 + l;
  b->y2 = b->y1 + l;
  b->x1 = truncf(b->x1); b->y1 = truncf(b->y1);
  b->x2 = truncf(b->x2); b->y2 = truncf(b->y2);
}

static void bbreg(mtcnn_box_t *b) {
  float w = b->x2 - b->x1 + 1, h = b->y2 - b->y1 + 1;
  b->x1 += b->reg[0] * w; b->y1 += b->reg[1] * h;
  b->x2 += b->reg[2] * w; b->y2 += b->reg[3] * h;
}

/* stable sort by descending score */
static void sort_desc(mtcnn_box_t *b, int n) {
  for (int i = 1; i < n; i++) {
    mtcnn_box_t v = b[i];
    int j = i;
    while (j > 0 && b[j - 1].score < v.score) { b[j] = b[j - 1]; j--; }
    b[j] = v;
  }
}

static float out1x1(const nvdla_tensor_t *t, int c) { return nvdla_bm_get_i8(t, c, 0, 0) * t->scale; }

/* run a 1x1-output network (R-Net / O-Net) on a crop of the frame */
static int run_crop(const nvdla_net_t *net, const src_t *frame, const mtcnn_box_t *b, int size) {
  src_t s = *frame;
  s.ox = (int)b->x1; s.oy = (int)b->y1;
  s.vw = (int)b->x2 - (int)b->x1 + 1;
  s.vh = (int)b->y2 - (int)b->y1 + 1;
  if (s.vw <= 0 || s.vh <= 0) return -1;
  resize_to_tensor(&s, size, size, nvdla_bm_input(net, 0));
  return nvdla_bm_run(net);
}

/* ------------------------------------------------------------------------ */
int mtcnn_detect(const uint8_t *frame, int h, int w, mtcnn_face_t *faces, int max_faces,
                 mtcnn_stats_t *st) {
  static mtcnn_box_t cand[MTCNN_MAX_CAND];
  static mtcnn_box_t scale_boxes[MTCNN_MAX_CAND];
  static float lms[MTCNN_MAX_ONET][10];
  mtcnn_stats_t dummy;
  if (!st) st = &dummy;
  memset(st, 0, sizeof(*st));
  uint64_t t_start = nvdla_hal_time(), t;
  src_t src = {frame, h, w, 0, 0, h, w};
  int n = 0;

  /* ---------------- stage 1: P-Net over the pyramid ---------------- */
  const float lthr0 = logf(DLA_THRESHOLD_0 / (1.0f - DLA_THRESHOLD_0));
  for (int si = 0; si < DLA_NUM_PYRAMID; si++) {
    const dla_pyramid_t *pl = &dla_pyramid[si];
    const nvdla_net_t *net = &dla_nets[pl->net];
    t = nvdla_hal_time();
    resize_to_tensor(&src, pl->h, pl->w, nvdla_bm_input(net, 0));
    st->t_pnet_pre += nvdla_hal_time() - t;
    t = nvdla_hal_time();
    if (nvdla_bm_run(net)) return -1;
    st->t_pnet_dla += nvdla_hal_time() - t;
    t = nvdla_hal_time();
    const nvdla_tensor_t *tl = nvdla_bm_tensor(net, "conv4-1");
    const nvdla_tensor_t *tr = nvdla_bm_tensor(net, "conv4-2");
    /* integer pre-filter: (l1 - l0) * scale >= logit(thr) */
    int dmin = (int)ceilf(lthr0 / tl->scale - 1e-4f);
    int ns = 0;
    /* image row-major order (like np.where in the reference) so that NMS breaks
     * ties between equal int8 scores the same way */
    for (int tx = 0; tx < tl->w; tx++) {       /* tensor column = image row    */
      for (int ty = 0; ty < tl->h; ty++) {     /* tensor row    = image column */
        int d = nvdla_bm_get_i8(tl, 1, ty, tx) - nvdla_bm_get_i8(tl, 0, ty, tx);
        if (d < dmin || ns >= MTCNN_MAX_CAND) continue;
        float sc = pl->scale;
        mtcnn_box_t *b = &scale_boxes[ns++];
        b->score = sigmoidf(d * tl->scale);
        b->x1 = floorf((2 * ty + 1) / sc);
        b->y1 = floorf((2 * tx + 1) / sc);
        b->x2 = floorf((2 * ty + 12) / sc);
        b->y2 = floorf((2 * tx + 12) / sc);
        for (int k = 0; k < 4; k++) b->reg[k] = nvdla_bm_get_i8(tr, k, ty, tx) * tr->scale;
      }
    }
    ns = nms(scale_boxes, ns, 0.5f, 0, NULL);
    for (int k = 0; k < ns && n < MTCNN_MAX_CAND; k++) cand[n++] = scale_boxes[k];
    st->t_pnet_post += nvdla_hal_time() - t;
  }
  if (n == 0) goto done;
  n = nms(cand, n, 0.7f, 0, NULL);
  for (int k = 0; k < n; k++) {
    mtcnn_box_t *b = &cand[k];
    float rw = b->x2 - b->x1, rh = b->y2 - b->y1;
    b->x1 += b->reg[0] * rw; b->y1 += b->reg[1] * rh;
    b->x2 += b->reg[2] * rw; b->y2 += b->reg[3] * rh;
    rerec_trunc(b);
  }
  sort_desc(cand, n);
  if (n > MTCNN_MAX_RNET) n = MTCNN_MAX_RNET;
  st->pnet_boxes = (uint32_t)n;

  /* ---------------- stage 2: R-Net ---------------- */
  t = nvdla_hal_time();
  {
    const nvdla_net_t *net = &dla_nets[DLA_NET_RNET];
    const nvdla_tensor_t *tl = nvdla_bm_tensor(net, "conv5-1");
    const nvdla_tensor_t *tr = nvdla_bm_tensor(net, "conv5-2");
    int m = 0;
    for (int k = 0; k < n; k++) {
      if (run_crop(net, &src, &cand[k], 24)) continue;
      st->rnet_in++;
      float score = sigmoidf(out1x1(tl, 1) - out1x1(tl, 0));
      if (score > DLA_THRESHOLD_1) {
        mtcnn_box_t b = cand[k];
        b.score = score;
        for (int j = 0; j < 4; j++) b.reg[j] = out1x1(tr, j);
        cand[m++] = b;
      }
    }
    n = nms(cand, m, 0.7f, 0, NULL);
    for (int k = 0; k < n; k++) {
      bbreg(&cand[k]);
      rerec_trunc(&cand[k]);
    }
    sort_desc(cand, n);
    if (n > MTCNN_MAX_ONET) n = MTCNN_MAX_ONET;
    st->rnet_boxes = (uint32_t)n;
  }
  st->t_rnet = nvdla_hal_time() - t;
  if (n == 0) goto done;

  /* ---------------- stage 3: O-Net ---------------- */
  t = nvdla_hal_time();
  {
    const nvdla_net_t *net = &dla_nets[DLA_NET_ONET];
    const nvdla_tensor_t *tl = nvdla_bm_tensor(net, "conv6-1");
    const nvdla_tensor_t *tr = nvdla_bm_tensor(net, "conv6-2");
    const nvdla_tensor_t *tp = nvdla_bm_tensor(net, "conv6-3");
    int m = 0;
    for (int k = 0; k < n; k++) {
      if (run_crop(net, &src, &cand[k], 48)) continue;
      st->onet_in++;
      float score = sigmoidf(out1x1(tl, 1) - out1x1(tl, 0));
      if (score > DLA_THRESHOLD_2) {
        mtcnn_box_t b = cand[k];
        float bw = b.x2 - b.x1 + 1, bh = b.y2 - b.y1 + 1;
        for (int j = 0; j < 5; j++) {
          lms[m][j] = out1x1(tp, j) * bw + b.x1 - 1;
          lms[m][5 + j] = out1x1(tp, 5 + j) * bh + b.y1 - 1;
        }
        b.score = score;
        for (int j = 0; j < 4; j++) b.reg[j] = out1x1(tr, j);
        bbreg(&b);
        cand[m++] = b;
      }
    }
    n = nms(cand, m, 0.7f, 1, lms);
  }
  st->t_onet = nvdla_hal_time() - t;

done:
  if (n > max_faces) n = max_faces;
  for (int k = 0; k < n; k++) {
    faces[k].box = cand[k];
    memcpy(faces[k].pts, lms[k], sizeof(faces[k].pts));
  }
  st->faces = (uint32_t)n;
  st->t_total = nvdla_hal_time() - t_start;
  return n;
}
