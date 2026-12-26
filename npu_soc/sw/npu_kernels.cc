// SPDX-License-Identifier: Apache-2.0
#include "npu_kernels.h"

#include <math.h>
#include <string.h>

#include "npu_kernels_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/pooling.h"

namespace npu {
void (*on_invoke)(TfLiteContext*) = nullptr;
uint32_t on_cpu;

namespace {
void Shapes(npu_conv_t* c, const TfLiteEvalTensor* in, const TfLiteEvalTensor* out) {
  c->in = in->data.int8;
  c->out = out->data.int8;
  c->in_h = in->dims->data[1], c->in_w = in->dims->data[2], c->in_c = in->dims->data[3];
  c->out_h = out->dims->data[1], c->out_w = out->dims->data[2], c->out_c = out->dims->data[3];
}

// Convolutions the NPU cannot do in one go, by rearranging the input on the chip first.
// Dilation: pixels whose columns agree modulo dw become neighbours, so each such group is an ordinary convolution; dilation
// in the vertical direction is a larger step from one kernel row to the next. Groups: the channels of a group are gathered.
bool RearrangedConv(npu_conv_t c, int dh, int dw, int group_c, bool depthwise) {
  if (dh * dw > 1 && (c.s_h != 1 || c.s_w != 1)) return false;
  if (!depthwise && dh * dw > 1 && group_c != c.in_c) return false;
  if (!depthwise && c.k_h * c.k_w * ((group_c + 7) / 8) > 512) return false;       // the driver cannot split these
  const bool all_bias = c.bias != nullptr;
  BorrowStage borrow;
  Work scope;
  const int ic = c.in_c, oc = c.out_c, iw = c.in_w, ih = c.in_h, ow = c.out_w, row = iw * ic, span = (c.k_h - 1) * dh + 1;
  const int pad_t = c.pad_t, pad_l = c.pad_l, groups = depthwise ? 1 : ic / group_c, fbytes = c.k_h * c.k_w * (depthwise ? 1 : group_c);
  const uint32_t constants = uint32_t(fbytes * oc) + uint32_t(oc) * 4;
  int filters = oc;                                              // that are on the chip at a time
  if (borrow.mine || constants < npu_work_left() / 3) {          // used by every job; and a borrowed staging area is not free for them
    c.weights = npu_view(c.weights, uint32_t(fbytes * oc));
    if (c.bias) c.bias = reinterpret_cast<const int32_t*>(npu_view(reinterpret_cast<const int8_t*>(c.bias), uint32_t(oc) * 4));
    if (!c.weights || (all_bias && !c.bias)) return false;
  } else if (!depthwise && npu_is_ext(c.weights)) {
    filters = NPU_STAGE_BYTES / fbytes & ~7;                     // at least 8, see above
    if (const int8_t* b = all_bias ? npu_view(reinterpret_cast<const int8_t*>(c.bias), uint32_t(oc) * 4) : nullptr) c.bias = reinterpret_cast<const int32_t*>(b);
  }
  const bool rearrange = dw > 1 || groups > 1;
  Together jobs;
  const auto range = [&](int y, int n, int* first) {
    const int lo = y * c.s_h - pad_t, hi = (y + n - 1) * c.s_h - pad_t + span;
    return *first = lo > 0 ? lo : 0, Min(hi, ih) - *first;
  };
  const npu_conv_t all = c;
  return ByRows(all.in, row, all.out, all.out_h, ow * oc, 1, range, [&](const int8_t* src, int first, int8_t* dst, int y, int n) {
    int at;
    const int rows = range(y, n, &at);                           // at == first
    int8_t* const t = rearrange ? npu_work_alloc(uint32_t(rows * row)) : nullptr;
    if (rearrange && !t) return false;
    if (groups > 1) {
      for (int g = 0; g < groups; g++) {
        const int go = oc / groups;
        if (npu_copy(src + g * group_c, t, group_c, rows * iw, ic, group_c)) return false;
        npu_conv_t p = all;
        p.in = t, p.in_c = group_c, p.in_h = rows, p.pad_t = first - (y * all.s_h - pad_t), p.out_h = n;
        p.weights = all.weights + g * go * fbytes, p.out = dst + g * go, p.out_c = go, p.out_step = oc;
        if (all.bias) p.bias = all.bias + g * go;
        if (all.mult) p.mult = all.mult + g * go, p.shift = all.shift + g * go;
        if (npu_conv(&p)) return false;
      }
      return true;
    }
    int start[64];                                               // where the pixels of each group begin in a rearranged row
    if (dw > 64) return false;
    for (int a = 0, s = 0; a < dw; s += (iw - a + dw - 1) / dw, a++) {
      start[a] = s;
      const Dim d[3] = {{rows, row, row}, {(iw - a + dw - 1) / dw, dw * ic, ic}, {ic, 1, 1}};
      if (dw > 1 && a < iw && !CopyNd(src + a * ic, t + s * ic, d, 3)) return false;
    }
    const int8_t* from = dw > 1 ? t : src;
    npu_conv_t p = all;
    p.custom_row = 1, p.row_step = dh * row, p.out_h = 1, p.out_step = dw * oc;
    for (int ch = 0; ch < oc; ch += filters) {
    if (filters < oc) {
      p.out_c = Min(filters, oc - ch);
      if (!(p.weights = npu_stage_in(all.weights + ch * fbytes, uint32_t(p.out_c * fbytes), 0))) return false;
      if (all.bias) p.bias = all.bias + ch;
      if (all.mult) p.mult = all.mult + ch, p.shift = all.shift + ch;
    }
    for (int oy = y; oy < y + n; oy++) {
      const int top = oy - pad_t, skip = top < 0 ? (-top + dh - 1) / dh : 0, r0 = top + skip * dh;   // kernel rows above the input
      p.pad_t = skip, p.in_h = (ih - 1 - r0) / dh + 1;
      for (int ox = 0; ox < dw && ox < ow; ox++) {
        const int a = ((ox - pad_l) % dw + dw) % dw, j = (ox - pad_l - a) / dw, col = j > 0 ? j : 0;
        p.pad_l = col - j, p.in_w = (iw - a + dw - 1) / dw - col, p.out_w = (ow - ox + dw - 1) / dw;
        if (p.in_w <= 0 || r0 >= ih) return false;
        p.in = from + (r0 - first) * row + (start[a] + col) * ic, p.out = dst + ((oy - y) * ow + ox) * oc + ch;
        if (depthwise ? npu_dwconv(&p) : npu_conv(&p)) return false;
      }
    }
    }
    return true;
  }, rearrange ? row : 0);
}

bool ConvCommon(TfLiteContext* context, TfLiteNode* node, int stride_h, int stride_w, int dil_h, int dil_w, bool dw) {
  const auto& d = *static_cast<const tflite::micro::OpDataConv*>(node->user_data);
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *w = GetEvalInput(context, node, 1);
  const TfLiteEvalTensor* bias = node->inputs->size == 3 ? GetEvalInput(context, node, 2) : nullptr;
  const TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (!Rank4(in) || w->type != kTfLiteInt8 || (bias && bias->type != kTfLiteInt32)) return false;
  npu_conv_t c = {};
  Shapes(&c, in, out);
  c.weights = w->data.int8;
  const int group_c = dw ? c.in_c : w->dims->data[3];             // input channels that one filter sees
  c.bias = bias ? bias->data.i32 : nullptr;
  c.mult = d.per_channel_output_multiplier;
  c.shift = d.per_channel_output_shift;
  c.k_h = w->dims->data[1], c.k_w = w->dims->data[2];
  c.s_h = stride_h, c.s_w = stride_w;
  c.pad_t = d.padding.height, c.pad_l = d.padding.width;
  c.in_off = -d.input_zero_point, c.out_off = d.output_zero_point;
  c.act_min = d.output_activation_min, c.act_max = d.output_activation_max;
  if (dw && c.in_c != c.out_c) {                                 // a depth multiplier: plain convolutions whose filters are 0 outside their own channel, HWO -> OHWI
    const int kk = c.k_h * c.k_w, oc = c.out_c, mult = oc / c.in_c, most = NPU_STAGE_BYTES / (kk * c.in_c), some = most < oc ? most & ~7 : oc;
    static int8_t few[2048] NPU_DMA;                             // a job whose filters are in npu_stage cannot wait in the queue for the next operators (npu_fuse.h), here it can
    int8_t* const full = kk * c.in_c * oc <= int(sizeof few) ? few : reinterpret_cast<int8_t*>(npu_stage);
    if (!some) return false;
    c.dil_h = dil_h, c.dil_w = dil_w;
    for (int f = 0; f < oc; f += some) {
      npu_conv_t p = c;
      if (npu_sync()) return false;                              // the job before may still read its filters
      p.out_c = Min(some, oc - f), p.weights = full, p.out = c.out + f, p.out_step = some < oc ? oc : 0;
      p.bias = c.bias ? c.bias + f : nullptr, p.mult = c.mult + f, p.shift = c.shift + f;
      memset(full, 0, size_t(kk * c.in_c * p.out_c));
      for (int o = 0; o < p.out_c; o++)
        for (int k = 0; k < kk; k++) full[(o * kk + k) * c.in_c + (f + o) / mult] = w->data.int8[k * oc + f + o];
      if (npu_conv(&p)) return false;
    }
    return true;
  }
  if (!dw && group_c == 1 && c.in_c == c.out_c && c.in_c > 1) {  // a depthwise convolution in disguise: weights OHW -> HWO
    BorrowStage borrow;
    Work scope;
    Together jobs;
    const int kk = c.k_h * c.k_w;
    npu_conv_t t = c;
    int8_t* const hwo = npu_work_alloc(uint32_t(kk * c.out_c));
    if (c.bias) t.bias = reinterpret_cast<const int32_t*>(npu_view(reinterpret_cast<const int8_t*>(c.bias), uint32_t(c.out_c) * 4));
    bool ok = hwo && (!c.bias || t.bias);
    if (ok) {
      Work source;
      const Dim order[2] = {{c.out_c, kk, 1}, {kk, 1, c.out_c}};
      const int8_t* const ohw = npu_view(c.weights, uint32_t(kk * c.out_c));
      ok = ohw && CopyNd(ohw, hwo, order, 2);
    }
    t.weights = hwo;
    if (ok) {
      npu_conv_t d = t;
      d.dil_h = dil_h, d.dil_w = dil_w;
      if (npu_dwconv(&d) == 0 || (dil_h * dil_w > 1 && RearrangedConv(t, dil_h, dil_w, 1, true))) return true;
    }
  }
  if (group_c == c.in_c) {                                       // npu_cop computes dilated convolutions directly
    npu_conv_t t = c;
    t.dil_h = dil_h, t.dil_w = dil_w;
    if ((dw ? npu_dwconv(&t) : npu_conv(&t)) == 0) return true;
    if (dil_h == 1 && dil_w == 1) return false;
  }
  return RearrangedConv(c, dil_h, dil_w, group_c, dw);
}

bool ConvFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLiteConvParams*>(node->builtin_data);
  return ConvCommon(context, node, p.stride_height, p.stride_width, p.dilation_height_factor, p.dilation_width_factor, false);
}

bool DwFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLiteDepthwiseConvParams*>(node->builtin_data);
  return ConvCommon(context, node, p.stride_height, p.stride_width, p.dilation_height_factor, p.dilation_width_factor, true);
}

bool PoolFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLitePoolParams*>(node->builtin_data);
  const auto& d = *static_cast<const tflite::micro::OpDataPooling*>(node->user_data);
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *out = GetEvalOutput(context, node, 0);
  if (!Rank4(in)) return false;
  npu_conv_t c = {};
  Shapes(&c, in, out);
  c.k_h = p.filter_height, c.k_w = p.filter_width;
  c.s_h = p.stride_height, c.s_w = p.stride_width;
  c.pad_t = d.padding.height, c.pad_l = d.padding.width;
  c.act_min = d.activation_min, c.act_max = d.activation_max;
  return npu_maxpool(&c) == 0;
}

bool AddFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::OpDataAdd*>(node->user_data);
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (out->type != kTfLiteInt8) return false;
  npu_add_t t = {nullptr, nullptr, nullptr, 0,
                 int(d.input1_offset), int(d.input2_offset), int(d.output_offset),
                 d.input1_multiplier, d.input2_multiplier, d.output_multiplier,
                 d.input1_shift, d.input2_shift, d.output_shift,
                 d.left_shift, int(d.output_activation_min), int(d.output_activation_max)};
  return Elementwise(a, b, out, &t, npu_add);
}

bool FcFn(TfLiteContext* context, TfLiteNode* node) {  // a 1x1 convolution over `batches` pixels
  const auto& d = *static_cast<const tflite::micro::OpDataFullyConnected*>(node->user_data);
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *w = GetEvalInput(context, node, 1);
  const TfLiteEvalTensor* bias = node->inputs->size == 3 ? GetEvalInput(context, node, 2) : nullptr;
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (in->type != kTfLiteInt8 || w->type != kTfLiteInt8 || d.filter_zero_point != 0 || (bias && bias->type != kTfLiteInt32)) return false;
  npu_conv_t c = {};
  c.in = in->data.int8, c.weights = w->data.int8, c.out = out->data.int8, c.bias = bias ? bias->data.i32 : nullptr;
  c.in_c = w->dims->data[w->dims->size - 1], c.out_c = w->dims->data[w->dims->size - 2];
  c.in_w = c.out_w = tflite::micro::GetTensorShape(out).FlatSize() / c.out_c;
  c.in_h = c.out_h = c.k_h = c.k_w = c.s_h = c.s_w = 1;
  c.in_off = -d.input_zero_point, c.out_off = d.output_zero_point;
  c.act_min = d.output_activation_min, c.act_max = d.output_activation_max;
  if (d.is_per_channel) c.mult = d.per_channel_output_multiplier, c.shift = d.per_channel_output_shift;
  c.u_mult = d.output_multiplier, c.u_shift = d.output_shift;
  return npu_conv(&c) == 0;
}

bool MulFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::OpDataMul*>(node->user_data);
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (a->type != kTfLiteInt8 || out->type != kTfLiteInt8) return false;
  npu_add_t t = {};
  t.a_off = -d.input1_zero_point, t.b_off = -d.input2_zero_point, t.out_off = d.output_zero_point;
  t.out_mult = d.output_multiplier, t.out_shift = d.output_shift;
  t.act_min = d.output_activation_min, t.act_max = d.output_activation_max;
  return Elementwise(a, b, out, &t, npu_mul);
}

// Average = window sum times 1 / (elements in the window), by the NPU. The factor is a little too large: that rounds ties away
// from zero, as the reference does, and changes nothing else (|sum / m| <= 128, m <= 4096).
bool AvgOnNpu(const TfLitePoolParams& p, const tflite::micro::OpDataPooling& d, const TfLiteEvalTensor* in, TfLiteEvalTensor* out) {
  struct Span { int lo, n; };
  const auto span = [](int i, int stride, int pad, int k, int n) {  // the window's part inside the input
    const int a = i * stride - pad, lo = a < 0 ? 0 : a;
    return Span{lo, Min(a + k, n) - lo};
  };
  const auto factor = [](npu_conv_t* c, int m) {
    int s = 0;
    while ((2 << s) < m) s++;
    c->u_shift = -s, c->u_mult = m == 1 ? 0x7fffffff : int32_t((uint64_t(1) << (31 + s)) / uint32_t(m)) + 2;
  };
  npu_conv_t c = {};
  Shapes(&c, in, out);
  c.k_h = p.filter_height, c.k_w = p.filter_width, c.s_h = p.stride_height, c.s_w = p.stride_width;
  c.act_min = d.activation_min, c.act_max = d.activation_max, c.pad_l = d.padding.width;
  const int ih = c.in_h, row = c.in_w * c.in_c, ch = c.out_c, ow = c.out_w, most = NPU_STAGE_BYTES / ch;
  if (c.k_h * c.k_w > 4096 || !most) return false;
  const auto down = [&](int y) { return span(y, c.s_h, d.padding.height, p.filter_height, ih); };
  const auto across = [&](int x) { return span(x, c.s_w, d.padding.width, c.k_w, c.in_w); };
  const int width = across(ow / 2).n;                              // that of most columns
  Together jobs;
  return ByRows(c.in, row, c.out, c.out_h, ow * ch, 1, [&](int y, int n, int* first) {
    const Span last = down(y + n - 1);
    return *first = down(y).lo, last.lo + last.n - *first;
  }, [&](const int8_t* x, int first, int8_t* o, int y0, int rows) {
    for (int y = y0, n; y < y0 + rows; y += n) {                   // rows with the same window height
      const Span v = down(y);
      for (n = 1; y + n < y0 + rows && n < most && down(y + n).n == v.n;) n++;
      const Span last = down(y + n - 1);
      c.in = x + (v.lo - first) * row, c.in_h = last.lo + last.n - v.lo, c.pad_t = v.lo - (y * c.s_h - d.padding.height);
      c.out = o + (y - y0) * ow * ch, c.out_h = n;
      factor(&c, v.n * width);
      if (npu_avgpool(&c)) return false;
      for (int i = 0; i < ow; i++) {                               // the columns at the sides
        const Span w = across(i);
        if (w.n == width) continue;
        npu_conv_t t = c;
        t.in += w.lo * ch, t.k_w = w.n, t.pad_l = 0, t.s_w = 1, t.out_w = 1, t.out = reinterpret_cast<int8_t*>(npu_stage);
        factor(&t, v.n * w.n);
        if (npu_avgpool(&t) || npu_copy(t.out, c.out + i * ch, ch, n, ch, ow * ch)) return false;
      }
    }
    return true;
  });
}

bool AvgFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLitePoolParams*>(node->builtin_data);
  const auto& d = *static_cast<const tflite::micro::OpDataPooling*>(node->user_data);
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *out = GetEvalOutput(context, node, 0);
  if (Rank4(in) && AvgOnNpu(p, d, in, const_cast<TfLiteEvalTensor*>(out))) return true;
  // otherwise (a large window in external memory) the NPU sums and the CPU divides
  uint32_t addr;
  if (!Rank4(in) || npu_addr(npu_stage, &addr)) return false;
  npu_conv_t c = {};
  Shapes(&c, in, out);
  c.k_h = p.filter_height, c.k_w = p.filter_width, c.s_h = p.stride_height, c.s_w = p.stride_width;
  c.pad_l = d.padding.width;
  int32_t* const sums = reinterpret_cast<int32_t*>(npu_stage);
  const int row = c.out_w * c.out_c, ih = c.in_h, oh = c.out_h, step = NPU_STAGE_BYTES / 4 / row;
  if (!step || c.k_h * c.k_w > 4096) return false;
  int8_t* o = out->data.int8;
  const auto span = [](int i, int stride, int pad, int k, int n) {  // window length inside the input
    const int a = i * stride - pad, lo = a < 0 ? 0 : a, hi = a + k < n ? a + k : n;
    return hi - lo;
  };
  for (int y0 = 0; y0 < oh; y0 += step) {
    const int n = Min(step, oh - y0), top = y0 * c.s_h - d.padding.height, from = top > 0 ? top : 0;
    c.in = in->data.int8 + from * c.in_w * c.in_c, c.in_h = Min(top + (n - 1) * c.s_h + c.k_h, ih) - from, c.pad_t = from - top, c.out_h = n;
    if (npu_sumpool(&c, sums)) return false;
    const int32_t* s = sums;
    int count = 0;
    uint32_t inverse = 0;                                          // 2^32 / count, exact for these ranges
    for (int y = y0; y < y0 + n; y++)
      for (int x = 0; x < c.out_w; x++) {
        const int m = span(y, c.s_h, d.padding.height, c.k_h, ih) * span(x, c.s_w, c.pad_l, c.k_w, c.in_w);
        if (m != count) count = m, inverse = 0xffffffffu / uint32_t(m) + 1;
        for (int i = 0; i < c.out_c; i++, s++) {
          const uint32_t a = uint32_t((*s < 0 ? -*s : *s) + m / 2);
          int v = m == 1 ? int(a) : int((uint64_t(a) * inverse) >> 32);
          if (*s < 0) v = -v;
          v = v < d.activation_min ? d.activation_min : v > d.activation_max ? d.activation_max : v;
          *o++ = int8_t(v);
        }
      }
  }
  return true;
}

// GELU: the table TensorFlow Lite builds for INT8 (lite/kernels/activations.cc), made once in Prepare.
struct GeluTable { int8_t v[256]; };

void* GeluInit(TfLiteContext* c, const char*, size_t) { return c->AllocatePersistentBuffer(c, sizeof(GeluTable)); }

TfLiteStatus GeluPrepare(TfLiteContext* c, TfLiteNode* n) {
  tflite::MicroContext* mc = tflite::GetMicroContext(c);
  TfLiteTensor *in = mc->AllocateTempInputTensor(n, 0), *o = mc->AllocateTempOutputTensor(n, 0);
  TF_LITE_ENSURE(c, in != nullptr && o != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(c, in->type, kTfLiteInt8);
  TF_LITE_ENSURE_TYPES_EQ(c, o->type, kTfLiteInt8);
  const bool approximate = static_cast<const TfLiteGeluParams*>(n->builtin_data)->approximate;
  const float inv = 1 / o->params.scale;
  auto* t = static_cast<GeluTable*>(n->user_data);
  for (int i = -128; i < 128; i++) {
    const float x = in->params.scale * float(i - in->params.zero_point);
    const float y = approximate ? 0.5f * x * (1.f + tanhf(0.5f * 1.12837916709551257390f * 1.41421356237309504880f * (x + 0.044715f * x * x * x)))
                                : 0.5f * x * erfcf(x * -0.70710678118654752440f);
    const int32_t q = int32_t(roundf(y * inv) + float(o->params.zero_point));
    t->v[uint8_t(i)] = int8_t(q < -128 ? -128 : q > 127 ? 127 : q);
  }
  mc->DeallocateTempTfLiteTensor(in);
  mc->DeallocateTempTfLiteTensor(o);
  return kTfLiteOk;
}

TfLiteStatus GeluInvoke(TfLiteContext* c, TfLiteNode* n) {
  if (on_invoke) on_invoke(c);
  return ApplyTable(c, n, static_cast<const GeluTable*>(n->user_data)->v);
}
}  // namespace

bool RowMaxima(const int8_t* x, int n, int step, int count, int8_t* top) {       // as pooling, one row of output pixels per job
  const int most = step <= 255 ? 4095 / step : 0;
  npu_conv_t c = {};
  c.in_h = c.out_h = c.k_h = c.s_h = c.in_c = c.out_c = 1, c.act_min = -128, c.act_max = 127, c.k_w = n, c.s_w = step;
  Together jobs;
  for (int i = 0; i < count; i += most) {
    c.in = x + i * step, c.out = top + i, c.out_w = Min(most, count - i), c.in_w = (c.out_w - 1) * step + n;
    if (!most || npu_maxpool(&c)) return false;
  }
  return npu_sync() == 0;
}

bool FillTable(TfLiteContext* c, TfLiteNode* n, TfLiteStatus (*reference)(TfLiteContext*, TfLiteNode*), int8_t* result) {
  TfLiteEvalTensor *in = const_cast<TfLiteEvalTensor*>(GetEvalInput(c, n, 0)), *out = GetEvalOutput(c, n, 0);
  if (ElementSize(in) != 1 || ElementSize(out) != 1) return false;
  alignas(4) static int8_t ramp[256], image[256];
  for (int i = 0; i < 256; i++) ramp[i] = int8_t(i);
  static struct { int size; int data[1]; } shape = {1, {256}};
  const TfLiteEvalTensor in0 = *in, out0 = *out;
  in->data.int8 = ramp, out->data.int8 = image;
  in->dims = out->dims = reinterpret_cast<TfLiteIntArray*>(&shape);
  const TfLiteStatus s = reference(c, n);
  *in = in0, *out = out0;
  memcpy(result, image, 256);
  return s == kTfLiteOk;
}

TfLiteStatus ApplyTable(TfLiteContext* c, TfLiteNode* n, const int8_t* result) {
  const uint8_t* in = GetEvalInput(c, n, 0)->data.uint8;
  TfLiteEvalTensor* out = GetEvalOutput(c, n, 0);
  const int len = Size(out);
  static int32_t table[256] NPU_DMA;
  if (len >= 256) {
    for (int i = 0; i < 256; i++) table[i] = result[i];
    if (npu_lut(reinterpret_cast<const int8_t*>(in), out->data.int8, len, table) == 0) return kTfLiteOk;
  }
  if (npu_sync()) return kTfLiteError;
  for (int i = 0; i < len; i++) out->data.int8[i] = result[in[i]];
  return kTfLiteOk;
}

bool ByTable(TfLiteContext* c, TfLiteNode* n, TfLiteStatus (*reference)(TfLiteContext*, TfLiteNode*)) {
  int8_t table[256];
  if (Size(GetEvalOutput(c, n, 0)) < 512 || !FillTable(c, n, reference, table)) return false;
  return ApplyTable(c, n, table) == kTfLiteOk;
}

TfLiteStatus ParseGelu(const tflite::Operator* op, tflite::micro::BuiltinDataAllocator* a, void** data) {
  auto* p = a->AllocatePOD<TfLiteGeluParams>();
  if (!p) return kTfLiteError;
  const auto* g = op->builtin_options_as_GeluOptions();
  p->approximate = g && g->approximate();
  *data = p;
  return kTfLiteOk;
}
TFLMRegistration Gelu() { return tflite::micro::RegisterOp(GeluInit, GeluPrepare, GeluInvoke); }
TFLMRegistration FullyConnected() { return Wrap<tflite::micro::Register_FULLY_CONNECTED, FcFn>(); }
TFLMRegistration Mul() { return Wrap<tflite::micro::Register_MUL, MulFn>(); }
TFLMRegistration AveragePool2D() { return Wrap<tflite::micro::Register_AVERAGE_POOL_2D, Images<AvgFn>>(); }
TFLMRegistration Logistic() { return Unary<tflite::micro::Register_LOGISTIC>(); }
TFLMRegistration Tanh() { return Unary<tflite::micro::Register_TANH>(); }
TFLMRegistration HardSwish() { return Unary<tflite::micro::Register_HARD_SWISH>(); }
TFLMRegistration LeakyRelu() { return Unary<tflite::micro::Register_LEAKY_RELU>(); }
TFLMRegistration Elu() { return Unary<tflite::micro::Register_ELU>(); }
TFLMRegistration Relu() { return Unary<tflite::micro::Register_RELU>(); }
TFLMRegistration Relu6() { return Unary<tflite::micro::Register_RELU6>(); }
TFLMRegistration Conv2D() { return Wrap<tflite::micro::Register_CONV_2D, Images<ConvFn>>(); }
TFLMRegistration DepthwiseConv2D() { return Wrap<tflite::micro::Register_DEPTHWISE_CONV_2D, Images<DwFn>>(); }
TFLMRegistration MaxPool2D() { return Wrap<tflite::micro::Register_MAX_POOL_2D, Images<PoolFn>>(); }
TFLMRegistration Add() { return Wrap<tflite::micro::Register_ADD, AddFn>(); }
}  // namespace npu
