// SPDX-License-Identifier: Apache-2.0
// Operators that only move data: TRANSPOSE, CONCATENATION, SPLIT(_V), SLICE, STRIDED_SLICE, PACK, UNPACK, PAD,
// DEPTH_TO_SPACE, SPACE_TO_DEPTH, SPACE_TO_BATCH_ND, BATCH_TO_SPACE_ND and RESIZE_NEAREST_NEIGHBOR. All of them are
// strided copies (CopyNd) that the NPU does at up to 4 bytes per cycle, for any element type.
#include "npu_kernels.h"
#include "npu_kernels_util.h"
#include "tensorflow/lite/micro/kernels/internal/strided_slice_logic.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/pad.h"

namespace npu {
namespace {
using tflite::micro::GetTensorShape;

// d[0..n) without dimensions of size 1 and with neighbours merged where both sides are contiguous.
int Simplify(const Dim* d, int n, Dim* o) {
  int m = 0;
  for (int i = 0; i < n; i++) {
    if (d[i].n == 1) continue;
    if (m && o[m - 1].from == d[i].n * d[i].from && o[m - 1].to == d[i].n * d[i].to) o[m - 1].n *= d[i].n, o[m - 1].from = d[i].from, o[m - 1].to = d[i].to;
    else o[m++] = d[i];
  }
  return m;
}

bool CopyChip(const int8_t* src, int8_t* dst, const Dim* d, int n) {      // both sides on the chip
  int len = 1, big = 0;
  if (n && d[n - 1].from == 1 && d[n - 1].to == 1) len = d[--n].n;        // the innermost block
  if (!n) return npu_copy(src, dst, len, 1, 0, 0) == 0;
  for (int i = 1; i < n; i++)
    if (d[i].n > d[big].n) big = i;
  const bool cpu = d[big].n * len < 12;                                   // not worth a job
  if (cpu && npu_sync()) return false;
  int at[kMaxDims] = {};
  for (;;) {
    int s = 0, t = 0, i = n - 1;
    for (int x = 0; x < n; x++) s += at[x] * d[x].from, t += at[x] * d[x].to;
    if (cpu) {
      for (int k = 0; k < d[big].n; k++)
        for (int j = 0; j < len; j++) dst[t + k * d[big].to + j] = src[s + k * d[big].from + j];
    } else if (npu_copy(src + s, dst + t, len, d[big].n, d[big].from, d[big].to)) {
      return false;
    }
    for (; i >= 0; i--) {
      if (i == big) continue;
      if (++at[i] < d[i].n) break;
      at[i] = 0;
    }
    if (i < 0) return true;
  }
}

bool CopyParts(const int8_t* src, int8_t* dst, const Dim* in, int count) {
  Dim d[kMaxDims];
  const int n = Simplify(in, count, d);
  const bool es = npu_is_ext(src), ed = npu_is_ext(dst);
  if (!es && !ed) return CopyChip(src, dst, d, n);
  if (n == 0 || (n == 1 && d[0].from == 1 && d[0].to == 1)) return npu_copy(src, dst, n ? d[0].n : 1, 1, 0, 0) == 0;
  int from = 1, to = 1, useful = 1, split = 0;
  for (int i = 0; i < n; i++) {
    from += (d[i].n - 1) * d[i].from, to += (d[i].n - 1) * d[i].to, useful *= d[i].n;
    const auto extent = [&](const Dim& x) { return (x.n - 1) * ((es ? x.from : 0) + (ed ? x.to : 0)); };
    if (extent(d[i]) > extent(d[split])) split = i;
  }
  const int need = (es ? from + 16 : 0) + (ed ? to + 16 : 0);
  if (need <= int(npu_work_left())) {
    Work scope;
    const int8_t* s = npu_view(src, uint32_t(from));
    int8_t* t = ed && to > useful ? const_cast<int8_t*>(npu_view(dst, uint32_t(to))) : npu_view_out(dst, uint32_t(to));
    return s && t && CopyChip(s, t, d, n) && npu_view_store(dst, t, uint32_t(to)) == 0;
  }
  if (!npu_work_left() || need / 64 > useful) return false;               // mostly gaps: the reference kernel is no worse
  const int half = d[split].n / 2;
  const Dim whole = d[split];
  d[split].n = half;
  if (!CopyParts(src, dst, d, n)) return false;
  d[split].n = whole.n - half;
  return CopyParts(src + half * whole.from, dst + half * whole.to, d, n);
}
}  // namespace

bool CopyNd(const void* src, void* dst, const Dim* d, int n, int size) {
  Dim o[kMaxDims];
  for (int i = 0; i < n; i++) {
    if (d[i].n <= 0) return true;                                         // empty
    if (d[i].from < 0 || d[i].to < 0) return false;
    o[i] = {d[i].n, d[i].from * size, d[i].to * size};
  }
  if (size > 1) o[n++] = {size, 1, 1};
  uint32_t addr;
  if (npu_addr(npu_stage, &addr)) return false;                           // no NPU
  Together jobs;
  return CopyParts(static_cast<const int8_t*>(src), static_cast<int8_t*>(dst), o, n);
}

namespace {
bool TransposeFn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *perm = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int rank = in->dims->size, size = ElementSize(in);
  if (!size || rank > 6) return false;
  int stride[6];
  Dim d[kMaxDims];
  for (int i = rank - 1, s = 1; i >= 0; i--) stride[i] = s, s *= in->dims->data[i];
  for (int i = rank - 1, s = 1; i >= 0; i--) {
    const int p = perm->data.i32[i];
    d[i] = {in->dims->data[p], stride[p], s};
    s *= in->dims->data[p];
  }
  return CopyNd(in->data.data, out->data.data, d, rank, size);
}

// Pieces of `whole` along an axis: joined (CONCATENATION, PACK) or separate (SPLIT, UNPACK).
struct Axis {
  int outer = 1, inner;                                                   // elements before the axis / after and including it
  Axis(const TfLiteEvalTensor* whole, int axis) {
    for (int i = 0; i < axis; i++) outer *= whole->dims->data[i];
    inner = Size(whole) / outer;
  }
};

template <bool kPack>
bool JoinFn(TfLiteContext* context, TfLiteNode* node) {
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int size = ElementSize(out), rank = out->dims->size, count = node->inputs->size;
  int axis = kPack ? static_cast<const TfLitePackParams*>(node->builtin_data)->axis : static_cast<const TfLiteConcatenationParams*>(node->builtin_data)->axis;
  if (axis < 0) axis += rank;
  const Axis a(out, axis);
  const auto part = [&](int i) { return GetEvalInput(context, node, i); };
  uint32_t addr;
  if (!size || npu_addr(npu_stage, &addr)) return false;
  for (int i = 0; i < count; i++)
    if (part(i)->type != out->type) return false;
  // An external output is put together on the chip, some outer rows at a time.
  const int row = a.inner * size;
  int8_t* const o = out->data.int8;
  Work scope;
  Together jobs;
  int rows = a.outer;
  if (npu_is_ext(o) && a.outer > 1) {
    const int room = int(npu_work_left()) / 2 - 32;
    if (room < row) return false;
    rows = Min(rows, room / row);
  }
  for (int r = 0; r < a.outer; r += rows) {
    Work strip;
    const int n = Min(rows, a.outer - r);
    int8_t* v = a.outer > 1 ? npu_view_out(o + r * row, uint32_t(n * row)) : o;
    if (!v) return false;
    for (int i = 0, at = 0; i < count; i++) {
      const int len = Size(part(i)) / a.outer * size;
      const Dim d[2] = {{n, len, row}, {len, 1, 1}};
      if (len && !CopyNd(part(i)->data.int8 + r * len, v + at, d, 2)) return false;
      at += len;
    }
    if (a.outer > 1 && npu_view_store(o + r * row, v, uint32_t(n * row))) return false;
  }
  return true;
}

bool SplitPieces(TfLiteContext* context, TfLiteNode* node, const TfLiteEvalTensor* in, int axis) {
  const int size = ElementSize(in);
  if (!size) return false;
  const Axis a(in, axis < 0 ? axis + in->dims->size : axis);
  Together jobs;
  for (int i = 0, at = 0; i < node->outputs->size; i++) {
    TfLiteEvalTensor* out = GetEvalOutput(context, node, i);
    const int len = Size(out) / a.outer;
    const Dim d[2] = {{a.outer, a.inner, len}, {len, 1, 1}};
    if (!CopyNd(in->data.int8 + at * size, out->data.data, d, 2, size)) return false;
    at += len;
  }
  return true;
}
bool SplitFn(TfLiteContext* c, TfLiteNode* n) { return SplitPieces(c, n, GetEvalInput(c, n, 1), GetEvalInput(c, n, 0)->data.i32[0]); }
bool SplitVFn(TfLiteContext* c, TfLiteNode* n) { return SplitPieces(c, n, GetEvalInput(c, n, 0), GetEvalInput(c, n, 2)->data.i32[0]); }
bool UnpackFn(TfLiteContext* c, TfLiteNode* n) { return SplitPieces(c, n, GetEvalInput(c, n, 0), static_cast<const TfLiteUnpackParams*>(n->builtin_data)->axis); }

bool SliceFn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *begin = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int rank = in->dims->size, size = ElementSize(in);
  if (!size || rank > 5 || out->dims->size != rank) return false;
  Dim d[kMaxDims];
  int at = 0;
  for (int i = rank - 1, s = 1, t = 1; i >= 0; i--) {
    at += int(begin->type == kTfLiteInt64 ? begin->data.i64[i] : begin->data.i32[i]) * s;
    d[i] = {out->dims->data[i], s, t};
    s *= in->dims->data[i], t *= out->dims->data[i];
  }
  return CopyNd(in->data.int8 + at * size, out->data.data, d, rank, size);
}

bool StridedSliceFn(TfLiteContext* context, TfLiteNode* node) {
  tflite::micro::StridedSliceParams p = *static_cast<const tflite::micro::StridedSliceParams*>(node->user_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int size = ElementSize(in);
  if (!size || in->dims->size > 5) return false;
  namespace ss = tflite::micro::strided_slice;
  const auto shape = tflite::micro::RuntimeShape::ExtendedShape(5, GetTensorShape(in));
  ss::StridedSlicePadIndices(&p, 5);
  Dim d[kMaxDims];
  int at = 0;
  for (int i = 4, s = 1, t = 1; i >= 0; i--) {
    const int start = ss::StridedSliceStartForAxis(p, shape, i), stop = ss::StridedSliceEndForAxis(p, shape, i, start), step = p.strides[i];
    const int n = step > 0 ? (stop - start + step - 1) / step : 0;
    if (step <= 0 || n <= 0) return false;
    at += start * s, d[i] = {n, step * s, t};
    s *= shape.Dims(i), t *= n;
  }
  return CopyNd(in->data.int8 + at * size, out->data.data, d, 5, size);
}

// [h][w][block][block][c]  <->  [h][block][w][block][c]
bool DepthSpace(const TfLiteEvalTensor* deep, const TfLiteEvalTensor* wide, int b, bool to_space) {
  const int size = ElementSize(deep), n = deep->dims->data[0], h = deep->dims->data[1], w = deep->dims->data[2], c = wide->dims->data[3], row = w * b * c;
  const int k[5] = {n * h, b, w, b, c}, d[5] = {w * b * b * c, b * c, b * b * c, c, 1}, s[5] = {b * row, row, b * c, c, 1};
  Dim x[kMaxDims];
  for (int i = 0; i < 5; i++) x[i] = {k[i], to_space ? d[i] : s[i], to_space ? s[i] : d[i]};
  return size && (to_space ? CopyNd(deep->data.data, wide->data.data, x, 5, size) : CopyNd(wide->data.data, deep->data.data, x, 5, size));
}
bool DepthToSpaceFn(TfLiteContext* c, TfLiteNode* n) {
  return DepthSpace(GetEvalInput(c, n, 0), GetEvalOutput(c, n, 0), static_cast<const TfLiteDepthToSpaceParams*>(n->builtin_data)->block_size, true);
}
bool SpaceToDepthFn(TfLiteContext* c, TfLiteNode* n) {
  return DepthSpace(GetEvalOutput(c, n, 0), GetEvalInput(c, n, 0), static_cast<const TfLiteSpaceToDepthParams*>(n->builtin_data)->block_size, false);
}

// Batch item (y * bw + x) * n + i of `blocks` holds the pixels of item i of `image` at (y, x) modulo the block size.
bool BatchSpace(const TfLiteEvalTensor* blocks, const TfLiteEvalTensor* image, const TfLiteEvalTensor* block, const TfLiteEvalTensor* pads, bool to_batch) {
  const int size = ElementSize(image), rank = image->dims->size;
  if (!size || rank < 3 || rank > 4) return false;
  const int bh = block->data.i32[0], bw = rank == 4 ? block->data.i32[1] : 1, top = pads->data.i32[0], left = rank == 4 ? pads->data.i32[2] : 0;
  const int n = image->dims->data[0], h = image->dims->data[1], w = rank == 4 ? image->dims->data[2] : 1, c = image->dims->data[rank - 1];
  const int gh = blocks->dims->data[1], gw = rank == 4 ? blocks->dims->data[2] : 1;
  const auto range = [](int phase, int pad, int step, int limit, int grid, int* first) {   // grid positions whose pixel is inside the image
    int a = phase - pad >= 0 ? 0 : (pad - phase + step - 1) / step, b = limit - 1 + pad - phase < 0 ? 0 : (limit - 1 + pad - phase) / step + 1;
    *first = a;
    return Min(b, grid) - a;
  };
  Together jobs;
  for (int i = 0; i < blocks->dims->data[0]; i++) {
    const int y = i / n / bw, x = i / n % bw;
    int y0, x0;
    const int ny = range(y, top, bh, h, gh, &y0), nx = range(x, left, bw, w, gw, &x0);
    if (ny <= 0 || nx <= 0) continue;
    int8_t* g = blocks->data.int8 + ((i * gh + y0) * gw + x0) * c * size;
    int8_t* p = image->data.int8 + (((i % n) * h + y0 * bh + y - top) * w + x0 * bw + x - left) * c * size;
    Dim d[3] = {{ny, gw * c, bh * w * c}, {nx, c, bw * c}, {c, 1, 1}};
    if (to_batch) for (Dim& e : d) { const int t = e.from; e.from = e.to, e.to = t; }
    if (!(to_batch ? CopyNd(p, g, d, 3, size) : CopyNd(g, p, d, 3, size))) return false;
  }
  return true;
}
bool SpaceToBatchFn(TfLiteContext* c, TfLiteNode* n) {
  TfLiteEvalTensor* out = GetEvalOutput(c, n, 0);
  const int32_t zero = static_cast<const tflite::micro::SpaceToBatchParams*>(n->user_data)->output_offset;
  Together jobs;
  if (out->type != kTfLiteInt8 || npu_fill(out->data.int8, int8_t(zero), Size(out), 1, 0)) return false;
  return BatchSpace(out, GetEvalInput(c, n, 0), GetEvalInput(c, n, 1), GetEvalInput(c, n, 2), true);
}
bool BatchToSpaceFn(TfLiteContext* c, TfLiteNode* n) {
  return BatchSpace(GetEvalInput(c, n, 0), GetEvalOutput(c, n, 0), GetEvalInput(c, n, 1), GetEvalInput(c, n, 2), false);
}

bool PadFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::OpData*>(node->user_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* pv = node->inputs->size == 3 ? GetEvalInput(context, node, 2) : nullptr;
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int rank = in->dims->size, extra = 4 - rank;
  if (in->type != kTfLiteInt8 || rank > 4) return false;
  int i[4] = {1, 1, 1, 1}, o[4] = {1, 1, 1, 1}, before[4] = {};
  for (int k = 0; k < rank; k++) i[extra + k] = in->dims->data[k], o[extra + k] = out->dims->data[k], before[extra + k] = d.params.left_padding[k];
  if (o[0] != i[0] && i[1] == 1 && o[1] == 1) i[1] = i[0], o[1] = o[0], before[1] = before[0], i[0] = o[0] = 1, before[0] = 0;
  if (o[0] != i[0]) return false;
  const int8_t v = pv ? *pv->data.int8 : int8_t(d.output_zero_point);
  Together jobs;
  const int row_i = i[2] * i[3], row_o = o[2] * o[3], left = before[2] * o[3], right = row_o - left - i[2] * o[3];
  for (int b = 0; b < i[0]; b++) {
    const auto range = [&](int y, int n, int* first) {                    // input rows that appear in output rows y .. y + n
      const int a = y - before[1] > 0 ? y - before[1] : 0, e = Min(y + n - before[1], i[1]);
      return *first = a, e > a ? e - a : 0;
    };
    const bool ok = ByRows(in->data.int8 + b * i[1] * row_i, row_i, out->data.int8 + b * o[1] * row_o, o[1], row_o, 1, range,
                           [&](const int8_t* src, int, int8_t* dst, int y, int n) {
      int first;
      const int rows = range(y, n, &first), top = rows ? first + before[1] - y : n;     // output rows above the first copied one
      int8_t* p = dst + top * row_o;
      if (top && npu_fill(dst, v, top * row_o, 1, 0)) return false;
      if (n > top + rows && npu_fill(p + rows * row_o, v, (n - top - rows) * row_o, 1, 0)) return false;
      if (!rows) return true;
      if (i[3] == o[3]) {
        if (left && npu_fill(p, v, left, rows, row_o)) return false;
        if (right && npu_fill(p + row_o - right, v, right, rows, row_o)) return false;
      } else if (!left && !right) {                                       // only channels
        const int after = o[3] - i[3] - before[3], n = rows * i[2];
        if (!before[3] && rows == o[1] && !npu_widen(src, dst, n, i[3], o[3], v)) return true;
        if (before[3] && npu_fill(p, v, before[3], n, o[3])) return false;
        if (after && npu_fill(p + o[3] - after, v, after, n, o[3])) return false;
      } else if (npu_fill(p, v, rows * row_o, 1, 0)) {
        return false;
      }
      const Dim m[3] = {{rows, row_i, row_o}, {i[2], i[3], o[3]}, {i[3], 1, 1}};
      return CopyNd(src, p + left + before[3], m, 3);
    });
    if (!ok) return false;
  }
  return true;
}

bool PowerOfTwoRatio(int in, int out, int* s) { return *s = out / in, *s * in == out && *s <= 16 && !(*s & (*s - 1)); }

bool NearestFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLiteResizeNearestNeighborParams*>(node->builtin_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (!Rank4(in) || p.align_corners) return false;
  const int h = in->dims->data[1], w = in->dims->data[2], c = in->dims->data[3];
  int sy, sx;
  if (!PowerOfTwoRatio(h, out->dims->data[1], &sy) || !PowerOfTwoRatio(w, out->dims->data[2], &sx)) return false;
  const int row = sx * w * c;
  Together jobs;
  return ByRows(in->data.int8, w * c, out->data.int8, h * sy, row, sy,
                [&](int y, int n, int* first) { return *first = y / sy, n / sy; },
                [&](const int8_t* src, int, int8_t* dst, int, int n) {
    for (int y = 0; y < n / sy; y++, src += w * c, dst += sy * row) {
      for (int x = 0; x < sx; x++)
        if (npu_copy(src, dst + x * c, c, w, c, sx * c)) return false;
      if (sy > 1 && npu_copy(dst, dst + row, row, sy - 1, 0, row)) return false;
    }
    return true;
  });
}
}  // namespace

TFLMRegistration Transpose() { return Wrap<tflite::micro::Register_TRANSPOSE, TransposeFn>(); }
TFLMRegistration Concatenation() { return Wrap<tflite::micro::Register_CONCATENATION, JoinFn<false>>(); }
TFLMRegistration Pack() { return Wrap<tflite::micro::Register_PACK, JoinFn<true>>(); }
TFLMRegistration Split() { return Wrap<tflite::micro::Register_SPLIT, SplitFn>(); }
TFLMRegistration SplitV() { return Wrap<tflite::micro::Register_SPLIT_V, SplitVFn>(); }
TFLMRegistration Unpack() { return Wrap<tflite::micro::Register_UNPACK, UnpackFn>(); }
TFLMRegistration Slice() { return Wrap<tflite::micro::Register_SLICE, SliceFn>(); }
TFLMRegistration StridedSlice() { return Wrap<tflite::micro::Register_STRIDED_SLICE, StridedSliceFn>(); }
TFLMRegistration DepthToSpace() { return Wrap<tflite::micro::Register_DEPTH_TO_SPACE, DepthToSpaceFn>(); }
TFLMRegistration SpaceToDepth() { return Wrap<tflite::micro::Register_SPACE_TO_DEPTH, SpaceToDepthFn>(); }
TFLMRegistration SpaceToBatchNd() { return Wrap<tflite::micro::Register_SPACE_TO_BATCH_ND, SpaceToBatchFn>(); }
TFLMRegistration BatchToSpaceNd() { return Wrap<tflite::micro::Register_BATCH_TO_SPACE_ND, BatchToSpaceFn>(); }
TFLMRegistration Pad() { return Wrap<tflite::micro::Register_PAD, PadFn>(); }
TFLMRegistration PadV2() { return Wrap<tflite::micro::Register_PADV2, PadFn>(); }
TFLMRegistration ResizeNearestNeighbor() { return Wrap<tflite::micro::Register_RESIZE_NEAREST_NEIGHBOR, Images<NearestFn>>(); }
}  // namespace npu
