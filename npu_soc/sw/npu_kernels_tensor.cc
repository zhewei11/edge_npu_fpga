// SPDX-License-Identifier: Apache-2.0
// NPU versions of the operators that U-Nets and transformers need besides convolutions and copies: TRANSPOSE_CONV,
// RESIZE_BILINEAR, MEAN, SUB, SQUARED_DIFFERENCE, BATCH_MATMUL, SOFTMAX and broadcasting ADD / MUL.
// They only combine what npu.c already offers (convolution, copy, fill, element-wise), and give the same bits as the
// reference kernels (npu_soc/sim/tb_kernels.cpp). SOFTMAX and SQUARED_DIFFERENCE stay on the CPU, with tables.
#include <string.h>

#include "npu_kernels.h"
#include "npu_kernels_util.h"
#include "tensorflow/lite/micro/kernels/batch_matmul.h"
#include "tensorflow/lite/micro/kernels/internal/common.h"
#include "tensorflow/lite/micro/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/padding.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/squared_difference.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/kernels/transpose_conv.h"

namespace npu {
using tflite::micro::MultiplyByQuantizedMultiplier;
namespace {
int8_t* const kStage = reinterpret_cast<int8_t*>(npu_stage);
inline int8_t Clamp8(int32_t v) { return int8_t(v < -128 ? -128 : v > 127 ? 127 : v); }

// How tensor x is broadcast to the shape of out. unit = length of the block that x supplies (kBlock) or fills (kRow).
enum Kind { kNone, kSame, kBlock, kRow };
Kind BroadcastKind(const TfLiteEvalTensor* x, const TfLiteEvalTensor* out, int* unit) {
  const int n = Size(out), m = Size(x), ro = out->dims->size, rx = x->dims->size;
  if (rx > ro) return kNone;
  if (m == n) return kSame;
  const auto dim = [&](int i) { return i < ro - rx ? 1 : x->dims->data[i - (ro - rx)]; };
  int i = 0;
  while (i < ro && dim(i) == 1) i++;                             // [1 .. 1, equal ..]: a block that repeats
  int j = i;
  while (j < ro && dim(j) == out->dims->data[j]) j++;
  if (j == ro) return *unit = m, kBlock;
  for (i = 0; i < ro && dim(i) == out->dims->data[i];) i++;      // [equal .., 1 .. 1]: every value fills a row
  while (i < ro && dim(i) == 1) i++;
  return i == ro ? (*unit = n / m, kRow) : kNone;
}
}  // namespace

bool Elementwise(const TfLiteEvalTensor* a, const TfLiteEvalTensor* b, TfLiteEvalTensor* out, npu_add_t* t, int (*op)(const npu_add_t*)) {
  struct Side { const int8_t* x; Kind kind; int unit; int8_t* row; } side[2] = {{a->data.int8, kNone, 1, kStage}, {b->data.int8, kNone, 1, kStage}};
  side[0].kind = BroadcastKind(a, out, &side[0].unit), side[1].kind = BroadcastKind(b, out, &side[1].unit);
  const int n = Size(out), spread = (side[0].kind != kSame) + (side[1].kind != kSame);
  int step = n, block = 1;
  if (spread && npu_sync()) return false;                        // the host reads the smaller operand
  Together jobs;
  if (spread) step = NPU_STAGE_BYTES / spread & ~7;
  if (spread == 2) side[1].row = kStage + step;
  for (const Side& s : side) {
    if (s.kind == kNone || (s.kind == kBlock && block > 1)) return false;
    if (s.kind == kBlock) block = s.unit;
  }
  if (block > step) return false;
  static int8_t ones[512] NPU_DMA;
  int row_unit = 1;                                              // chunks of whole rows, which one job can fill
  for (const Side& s : side)
    if (s.kind == kRow && (block == 1 || block % s.unit == 0) && s.unit <= Min(step, int(sizeof ones)) && block <= 4095 * s.unit) row_unit = s.unit, step = Min(step, 4095 * s.unit);
  if (row_unit > 1) memset(ones, 1, size_t(row_unit));
  step -= step % (block > 1 ? block : row_unit);                 // whole blocks consist of whole rows
  for (const Side& s : side) {
    if (s.kind != kBlock) continue;                              // the same for every chunk
    const int reps = Min(step, n) / s.unit;
    memcpy(s.row, s.x, size_t(s.unit));
    if (s.unit == 1 ? npu_fill(s.row, s.x[0], reps, 1, 0) : reps > 1 && npu_copy(s.row, s.row + s.unit, s.unit, reps - 1, 0, s.unit)) return false;
  }
  for (int i = 0; i < n; i += step) {
    const int len = Min(step, n - i);
    bool host = i == 0;                                          // it may write to the rows: no job is still going to read them
    for (const Side& s : side) {
      if (s.kind != kRow) continue;
      if (row_unit > 1) {
        npu_conv_t c = {};
        c.in = s.x + i / row_unit, c.out = s.row, c.weights = ones, c.in_c = 1, c.out_c = row_unit, c.in_w = c.out_w = len / row_unit;
        c.in_h = c.out_h = c.k_h = c.k_w = c.s_h = c.s_w = 1, c.u_mult = 1 << 30, c.u_shift = 1, c.act_min = -128, c.act_max = 127;
        if (npu_conv(&c) == 0) continue;
      }
      for (int k = 0, m; k < len; k += m) {                      // rows of unit elements, the first and last may be cut
        m = Min(s.unit - (i + k) % s.unit, len - k);
        const int8_t v = s.x[(i + k) / s.unit];
        if (m >= 64) {
          if (npu_fill(s.row + k, v, m, 1, 0)) return false;
          continue;
        }
        if (!host && npu_sync()) return false;
        host = true, memset(s.row + k, v, size_t(m));
      }
    }
    t->a = side[0].kind == kSame ? side[0].x + i : side[0].row;
    t->b = side[1].kind == kSame ? side[1].x + i : side[1].row;
    t->out = out->data.int8 + i, t->len = len;
    if (op(t)) return false;
  }
  return true;
}

namespace {
bool SubFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::OpDataSub*>(node->user_data);
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (out->type != kTfLiteInt8) return false;
  // a - b is done as a + (-m) * b. Rounding is "half up", so this differs only if m * b lies exactly half way, which
  // needs (trailing zeros of m) + (trailing zeros of b, 0..7) == ties: leave those rare cases to the reference.
  const int ties = 30 - d.input2_shift - d.left_shift - __builtin_ctz(uint32_t(d.input2_multiplier));
  if (ties >= 0 && ties <= 7)
    for (int i = 0, m = Size(b); i < m; i++)
      if (((b->data.int8[i] + d.input2_offset) & ((2 << ties) - 1)) == 1 << ties) return false;
  npu_add_t t = {};
  t.a_off = d.input1_offset, t.b_off = d.input2_offset, t.out_off = d.output_offset;
  t.a_mult = d.input1_multiplier, t.b_mult = -d.input2_multiplier, t.out_mult = d.output_multiplier;
  t.a_shift = d.input1_shift, t.b_shift = d.input2_shift, t.out_shift = d.output_shift;
  t.left_shift = d.left_shift, t.act_min = d.output_activation_min, t.act_max = d.output_activation_max;
  return Elementwise(a, b, out, &t, npu_add);
}

// MEAN over one contiguous group of dimensions: [outer][reduced][inner] with outer or inner = 1.
bool MeanFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::OpDataReduce*>(node->user_data);
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *axis = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int rank = in->dims->size;
  if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8 || rank > 6) return false;
  bool reduced[6] = {};
  for (int i = 0; i < d.num_axis; i++) {
    const int a = axis->data.i32[i];
    reduced[a < 0 ? a + rank : a] = true;
  }
  int outer = 1, count = 1, inner = 1, state = 0;
  for (int i = 0; i < rank; i++) {
    const int n = in->dims->data[i];
    if (n == 1) continue;
    if (reduced[i]) {
      if (state == 2) return false;
      state = 1, count *= n;
    } else if (state == 0) {
      outer *= n;
    } else {
      state = 2, inner *= n;
    }
  }
  int32_t* sums = static_cast<int32_t*>(context->GetScratchBuffer(context, d.scratch_accumulator_idx));
  if (inner == 1) {
    if (count > 1024) return false;
    for (int i = 0; i < outer; i += 4095)
      if (npu_rowsum(in->data.int8 + i * count, Min(4095, outer - i), count, sums + i)) return false;
  } else if (outer == 1) {
    int w = Min(count, 255);
    while (count % w) w--;
    npu_conv_t c = {};
    c.in = in->data.int8, c.k_h = c.in_h = count / w, c.k_w = c.in_w = w, c.in_c = c.out_c = inner;
    c.out_h = c.out_w = c.s_h = c.s_w = 1;
    if (npu_sumpool(&c, sums)) return false;
  } else {
    return false;
  }
  // as in reference_ops::QuantizedMeanOrSum
  int shift = 31 - __builtin_clz(uint32_t(count));
  shift = Min(shift, 31 + d.shift);
  const int32_t mult = int32_t((int64_t(d.multiplier) << shift) / count);
  const int n = outer * inner;
  for (int i = 0; i < n; i++)
    out->data.int8[i] = Clamp8(MultiplyByQuantizedMultiplier(sums[i] - d.input_zp * count, mult, d.shift - shift) + d.output_zp);
  return true;
}

// Matrix product of two activations. Row j of the (transposed) right matrix becomes filter j of a convolution over the
// rows of the left one. The right zero point adds zp * sum(row of left): that is a second kernel row which reads the same
// input row again (row step 0) with a constant weight.
bool MatMulFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLiteBatchMatMulParams*>(node->builtin_data);
  const auto& d = *static_cast<const tflite::micro::OpDataBatchMatmul*>(node->user_data);
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const TfLiteEvalTensor* const given = a;
  if (p.adj_x) a = d.lhs_transposed_tensor;                      // the reference kernel has memory for this
  if (given->type != kTfLiteInt8 || b->type != kTfLiteInt8 || !a) return false;
  const auto& q = *d.quantization;
  const int ra = a->dims->size, rb = b->dims->size;
  const int k = a->dims->data[ra - 1], m = out->dims->data[out->dims->size - 1];
  const bool one = Size(b) == k * m;                             // the same right matrix for all: one long left matrix
  const int n = one ? Size(a) / k : a->dims->data[ra - 2], batches = Size(a) / (n * k), off = -q.rhs_zero_point;
  if (Size(b) != batches * k * m || Size(out) != batches * n * m) return false;
  for (int i = 1; !one && i <= Min(ra, rb) - 2; i++)
    if (a->dims->data[ra - 2 - i] != b->dims->data[rb - 2 - i]) return false;
  const int taps = off == 0 ? 1 : off == 128 ? 3 : 2, filter = taps * k;
  const int step = Min(NPU_STAGE_BYTES / filter & ~7, 512);
  if (!step) return false;
  npu_conv_t c = {};
  c.in_h = c.k_h = taps, c.in_c = k, c.out_h = c.k_w = c.s_h = c.s_w = 1;
  c.weights = kStage, c.custom_row = 1, c.row_step = 0, c.out_step = m;
  c.in_off = -q.lhs_zero_point, c.out_off = q.output_zero_point;
  c.act_min = q.output_activation_min, c.act_max = q.output_activation_max;
  c.u_mult = q.output_multiplier, c.u_shift = q.output_shift;
  const int group = step >= m ? Min(NPU_STAGE_BYTES / (filter * m), batches) : 0;       // small matrices: prepare several at a time
  Together jobs;
  if (p.adj_x) {
    const int rows = a->dims->data[ra - 2], all = rows * k;
    const Dim t[3] = {{Size(a) / all, all, all}, {rows, 1, k}, {k, rows, 1}};
    if (!CopyNd(given->data.int8, a->data.int8, t, 3)) return false;
  }
  if (group > 1 && taps > 1 && npu_fill(kStage + k, int8_t(off == 128 ? 64 : off), filter - k, group * m, filter)) return false;
  for (int i = 0; group > 1 && i < batches; i++) {
    if (i % group == 0) {
      const Dim d[3] = {{Min(group, batches - i), k * m, filter * m}, {m, p.adj_y ? k : 1, filter}, {k, p.adj_y ? 1 : m, 1}};
      if (!CopyNd(b->data.int8 + i * k * m, kStage, d, 3)) return false;
    }
    c.weights = kStage + i % group * filter * m, c.out_c = m;
    if (!ByRows(a->data.int8 + i * n * k, k, out->data.int8 + i * n * m, n, m, 1, [&](int y, int rows, int* first) { return *first = y, rows; },
                [&](const int8_t* x, int, int8_t* y, int, int rows) {
          c.in = x, c.in_w = c.out_w = rows, c.out = y;
          return rows <= 4095 && npu_conv(&c) == 0;
        })) return false;
  }
  if (group <= 1 && taps > 1 && npu_fill(kStage + k, int8_t(off == 128 ? 64 : off), filter - k, Min(step, m), filter)) return false;
  for (int i = 0; group <= 1 && i < batches; i++) {
    Work scope;                                                  // the right matrix stays on the chip, the others go by rows
    const int8_t *lhs = a->data.int8 + i * n * k, *rhs = b->data.int8 + i * k * m;
    if (npu_is_ext(rhs) && uint32_t(k * m) < npu_work_left() / 2 && !(rhs = npu_view(rhs, uint32_t(k * m)))) return false;
    for (int j = 0; j < m; j += step) {
      const int f = Min(step, m - j);
      const Dim d[2] = {{f, p.adj_y ? k : 1, filter}, {k, p.adj_y ? 1 : m, 1}};
      if (!CopyNd(rhs + (p.adj_y ? j * k : j), kStage, d, 2)) return false;
      if (!ByRows(lhs, k, out->data.int8 + i * n * m, n, m, 1, [&](int y, int rows, int* first) { return *first = y, rows; },
                  [&](const int8_t* x, int, int8_t* y, int, int rows) {
            c.out_c = f;
            for (int r = 0; r < rows; r += 4095) {
              c.in = x + r * k, c.in_w = c.out_w = Min(4095, rows - r), c.out = y + r * m + j;
              if (npu_conv(&c)) return false;
            }
            return true;
          }, 0, f < m)) return false;
    }
  }
  return true;
}

// Enlarging by 2, 4 or 8 per direction. Output columns that agree modulo the factor share their two weights, so each such
// group is one depthwise job per output row; columns and rows outside the outermost centres replicate the edge.
bool BilinearByPhase(const TfLiteEvalTensor* in, TfLiteEvalTensor* out, const TfLiteResizeBilinearParams& p) {
  if (p.align_corners) return false;
  const int h = in->dims->data[1], w = in->dims->data[2], ch = in->dims->data[3], sy = out->dims->data[1] / h, sx = out->dims->data[2] / w;
  const auto ok = [&](int s) { return s == 1 || s == 2 || s == 4 || (s == 8 && !p.half_pixel_centers); };
  if (sy * h != out->dims->data[1] || sx * w != out->dims->data[2] || !ok(sy) || !ok(sx)) return false;
  if (npu_enlarge(in->data.int8, out->data.int8, h, w, ch, sy, sx, p.half_pixel_centers) == 0) return true;
  // position of output index i in the input: whole part (may be -1) and fraction / one
  struct At { int whole, frac; };
  const auto at = [&](int i, int s) -> At {
    if (!p.half_pixel_centers) return {i / s, i % s};
    const int v = 2 * i + 1 - s;                                 // in units of 1 / 2s
    return {v < 0 ? -1 : v / (2 * s), v < 0 ? v + 2 * s : v % (2 * s)};
  };
  const int oney = p.half_pixel_centers ? 2 * sy : sy, onex = p.half_pixel_centers ? 2 * sx : sx, row = sx * w * ch;
  alignas(8) static int8_t weight[9][32] NPU_DMA;                        // [group, or a single column][kernel pixel x 8 lanes]
  int have = -1;
  Together jobs;
  npu_conv_t c = {};
  c.in_h = c.k_h = 2, c.in_c = c.out_c = ch, c.out_h = c.s_h = c.s_w = 1, c.custom_row = 1;
  c.u_mult = 1 << 30, c.u_shift = 1 - __builtin_ctz(unsigned(oney * onex)), c.act_min = -128, c.act_max = 127;
  return ByRows(in->data.int8, w * ch, out->data.int8, h * sy, row, 1,
                [&](int y, int n, int* first) {
                  const int a = at(y, sy).whole, b = at(y + n - 1, sy).whole + 1;
                  return *first = a < 0 ? 0 : a, Min(b, h - 1) - *first + 1;
                },
                [&](const int8_t* src, int first, int8_t* dst, int from, int n) {
    for (int y = from; y < from + n; y++, dst += row) {
      const At v = at(y, sy);
      if (have != v.frac) {
        if (npu_sync()) return false;                            // the rows before use the weights
        have = v.frac;
        for (int g = 0; g <= sx; g++) {
          const int fx = g < sx ? at(g, sx).frac : 0, cols = g < sx ? 2 : 1;
          for (int i = 0; i < 2 * cols; i++) memset(&weight[g][i * 8], (i / cols ? v.frac : oney - v.frac) * (i % cols ? fx : onex - fx), 8);
        }
      }
      const int y0 = v.whole < 0 ? 0 : v.whole, y1 = Min(v.whole + 1, h - 1);
      c.row_step = (y1 - y0) * w * ch;
      const auto job = [&](int x, int col, int count, int step, int kind) {
        c.in = src + ((y0 - first) * w + col) * ch, c.out = dst + x * ch, c.out_step = step * ch;
        c.out_w = count, c.k_w = kind == sx ? 1 : 2, c.in_w = count + c.k_w - 1, c.weights = weight[kind];
        return count <= 0 || npu_dwshare(&c) == 0;
      };
      for (int g = 0; g < sx; g++) {
        const At u = at(g, sx);                                  // columns g, g + sx, ..: whole parts u.whole, u.whole + 1, ..
        if (u.whole < 0 ? !job(g, 0, 1, 1, sx) || !job(g + sx, 0, w - 1, sx, g)
                        : !job(g, 0, w - 1, sx, g) || !job(g + (w - 1) * sx, w - 1, 1, 1, sx)) return false;
      }
    }
    return true;
  });
}

// Any other size: on the CPU, the arithmetic of the reference kernel in two passes, first between two rows of the input.
bool BilinearFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const TfLiteResizeBilinearParams*>(node->builtin_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (!Rank4(in)) return false;
  const int h = in->dims->data[1], w = in->dims->data[2], ch = in->dims->data[3], oh = out->dims->data[1], ow = out->dims->data[2];
  if (h * w == 1 && npu_copy(in->data.int8, out->data.int8, ch, oh * ow, 0, ch) == 0) return true;
  if (BilinearByPhase(in, out, p)) return true;
  if (npu_sync()) return false;                                  // from here on the host reads the input
  struct At { int from, to, frac; };
  if (int(sizeof(At)) * ow + 4 * w * ch > NPU_STAGE_BYTES) return false;
  At* const column = reinterpret_cast<At*>(npu_stage);
  int32_t* const line = reinterpret_cast<int32_t*>(column + ow);
  const auto at = [&](int i, int n, int o) -> At {               // position of output i in the input, in units of 1 / 1024
    const int scale = p.align_corners && o > 1 ? (1024 * (n - 1) + (o - 1) / 2) / (o - 1) : (1024 * n + o / 2) / o;
    const int v = i * scale + (p.half_pixel_centers ? scale / 2 - 512 : 0), lo = v / 1024 > 0 ? v / 1024 : 0;
    return {lo, Min((v + 1023) / 1024, n - 1), v - 1024 * lo};
  };
  for (int x = 0; x < ow; x++) column[x] = at(x, w, ow), column[x].from *= ch, column[x].to *= ch;
  int8_t* o = out->data.int8;
  for (int y = 0; y < oh; y++) {
    const At v = at(y, h, oh);
    const int8_t *a = in->data.int8 + v.from * w * ch, *b = in->data.int8 + v.to * w * ch;
    for (int i = 0; i < w * ch; i++) line[i] = a[i] * (1024 - v.frac) + b[i] * v.frac;
    for (int x = 0; x < ow; x++) {
      const int32_t *l = line + column[x].from, *r = line + column[x].to, f = column[x].frac, g = 1024 - f;
      for (int c = 0; c < ch; c++) *o++ = int8_t((l[c] * g + r[c] * f + (1 << 19)) >> 20);
    }
  }
  return true;
}

// The reference arithmetic with its two exp() evaluations per element taken from a table.
bool SoftmaxFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::SoftmaxParams*>(node->user_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8) return false;
  using tflite::micro::FixedPoint;
  static int32_t exp0[256], exp12[256];                          // exp(-i): as Q0.31 (-1: not computed yet) and rescaled for the sum
  static int32_t mult;
  static int shift = -1, count;
  if (mult != d.input_multiplier || shift != d.input_left_shift || count != Min(256, 1 - d.diff_min)) {
    mult = d.input_multiplier, shift = d.input_left_shift, count = Min(256, 1 - d.diff_min);
    for (int i = 0; i < 256; i++) exp0[i] = i < count ? -1 : 0, exp12[i] = 0;
  }
  const auto compute = [](int i) {
    const auto e = tflite::micro::exp_on_negative_values(
        FixedPoint<int32_t, 5>::FromRaw(tflite::micro::MultiplyByQuantizedMultiplierGreaterThanOne(-i, mult, shift)));
    exp0[i] = e.raw(), exp12[i] = tflite::micro::Rescale<12>(e).raw();
  };
  const int depth = in->dims->data[in->dims->size - 1], rows = Size(in) / depth;
  const int8_t* x = in->data.int8;
  int8_t* y = out->data.int8;
  bool npu = true;                                               // it finds the maximum of each row
  for (int r = 0; r < rows; r++, x += depth, y += depth) {
    const int k = r % NPU_STAGE_BYTES;
    int top = -128, bits;
    int32_t sum = 0;
    if (npu && k == 0) npu = RowMaxima(x, depth, depth, Min(rows - r, NPU_STAGE_BYTES), kStage);
    if (npu) top = kStage[k];
    else for (int i = 0; i < depth; i++) top = x[i] > top ? x[i] : top;
    for (int i = 0; i < depth; i++) {
      const int k = top - x[i];
      if (exp0[k] < 0) compute(k);
      sum += exp12[k];
    }
    // RoundingDivideByPOT(scale * exp0, s) with s = bits + 23 >= 23: both factors are positive, so its two roundings are
    // (scale * exp0 + 2^30 + 2^(s + 30)) >> (s + 31).
    const int32_t scale = tflite::micro::GetReciprocal(sum, 12, &bits);
    const int64_t round = (int64_t(1) << 30) + (int64_t(1) << (bits + 53));
    for (int i = 0; i < depth; i++) {
      const int32_t v = MulHigh(scale, exp0[top - x[i]], round, bits + 22);
      y[i] = int8_t((v > 255 ? 255 : v) - 128);
    }
  }
  return true;
}

bool SquaredDifferenceFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = static_cast<const tflite::micro::OpDataSquaredDifference*>(node->user_data)->arithmetic_params;
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  int unit = 0;
  if (out->type != kTfLiteInt8 || BroadcastKind(a, out, &unit) != kSame || BroadcastKind(b, out, &unit) != kRow) return false;
  static int32_t scaled[256];
  for (int i = -128; i < 128; i++)
    scaled[i + 128] = MultiplyByQuantizedMultiplier((i + d.input1_offset) * (1 << d.left_shift), d.input1_multiplier, d.input1_shift);
  const int n = Size(out), right = -d.output_shift - 1;          // result = (e * e * mult + round) >> (32 + right)
  const int8_t *x = a->data.int8, *m = b->data.int8;
  int8_t* y = out->data.int8;
  if (right < 0 || right > 30) return false;
  const int64_t round = int64_t(1) << (31 + right);
  const int32_t mult = d.output_multiplier, zero = d.output_offset, lo = d.quantized_activation_min, hi = d.quantized_activation_max;
  // right > 0: the rounding constant has no low word, so the upper word of the product is enough. zero >= lo: squares are never below lo.
  const bool simple = right > 0 && zero >= lo;
  const int32_t half = int32_t(round >> 32);
  for (int i = 0; i < n; i += unit) {
    const int32_t t = MultiplyByQuantizedMultiplier((*m++ + d.input2_offset) * (1 << d.left_shift), d.input2_multiplier, d.input2_shift);
    if (simple) {
      const int32_t* const centre = scaled + 128;
      for (const int8_t* const end = x + unit; x != end;) {
        const int32_t e = centre[*x++] - t;
        const int32_t v = ((int32_t((int64_t(e * e) * mult) >> 32) + half) >> right) + zero;
        *y++ = int8_t(v > hi ? hi : v);
      }
    } else {
      for (int k = 0; k < unit; k++) {
        const int32_t e = scaled[*x++ + 128] - t;
        const int32_t v = MulHigh(e * e, mult, round, right) + zero;
        *y++ = int8_t(v < lo ? lo : v > hi ? hi : v);
      }
    }
  }
  return true;
}

// ---- TRANSPOSE_CONV. The reference needs an INT32 copy of the output as scratch memory; the NPU version does not, so
// Prepare decides which one runs.
struct TransposeConvData {
  void* reference;
  bool npu;
  int32_t *mult, *shift;
  TfLitePaddingValues pad;
  int in_off, out_off;
  int32_t act_min, act_max;
};
TFLMRegistration tconv_reference;

void* TransposeConvInit(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<TransposeConvData*>(context->AllocatePersistentBuffer(context, sizeof(TransposeConvData)));
  if (d) d->reference = tconv_reference.init(context, buffer, length);
  return d;
}

TfLiteStatus TransposeConvPrepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<TransposeConvData*>(node->user_data);
  const auto& p = *static_cast<const TfLiteTransposeConvParams*>(node->builtin_data);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor *f = mc->AllocateTempInputTensor(node, 1), *in = mc->AllocateTempInputTensor(node, 2);
  TfLiteTensor* bias = node->inputs->size == 4 ? mc->AllocateTempInputTensor(node, 3) : nullptr;
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, f && in && out);
  uint32_t addr;
  const int fh = f->dims->data[1], fw = f->dims->data[2], oc = f->dims->data[0], ic = f->dims->data[3];
  const int tw = (fw + p.stride_width - 1) / p.stride_width, taps = ((fh + p.stride_height - 1) / p.stride_height) * tw;
  d->npu = in->type == kTfLiteInt8 && f->type == kTfLiteInt8 && (!bias || bias->type == kTfLiteInt32) &&
           npu_addr(d, &addr) == 0 && tw * ((ic + 7) / 8) <= 512 && taps * ic <= NPU_STAGE_BYTES && ic <= 4096 &&
           (taps * ((ic + 7) / 8) <= 512 || out->dims->data[2] <= 128 * p.stride_width);          // else: npu_conv adds up partial sums
  TfLiteStatus status = kTfLiteOk;
  if (d->npu) {
    d->mult = static_cast<int32_t*>(context->AllocatePersistentBuffer(context, size_t(oc) * 4));
    d->shift = static_cast<int32_t*>(context->AllocatePersistentBuffer(context, size_t(oc) * 4));
    int h, w, shift;
    int32_t mult;
    d->pad = tflite::micro::ComputePaddingHeightWidth(p.stride_height, p.stride_width, 1, 1, out->dims->data[1], out->dims->data[2], fh, fw, p.padding, &h, &w);
    d->in_off = -in->params.zero_point, d->out_off = out->params.zero_point;
    status = tflite::micro::PopulateConvolutionQuantizationParams(context, in, f, bias, out, p.activation, &mult, &shift, &d->act_min, &d->act_max, d->mult, d->shift, oc);
  }
  mc->DeallocateTempTfLiteTensor(f);
  mc->DeallocateTempTfLiteTensor(in);
  if (bias) mc->DeallocateTempTfLiteTensor(bias);
  mc->DeallocateTempTfLiteTensor(out);
  return d->npu ? status : CallReference(context, node, tconv_reference.prepare);
}

// Output pixels whose (position + padding) mod stride agree see the same subset of the kernel, every stride-th tap in
// reverse order. So each of the stride_h x stride_w phases is an ordinary convolution with stride 1.
bool TransposeConvFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const TransposeConvData*>(node->user_data);
  const auto& p = *static_cast<const TfLiteTransposeConvParams*>(node->builtin_data);
  const TfLiteEvalTensor *f = GetEvalInput(context, node, 1), *in = GetEvalInput(context, node, 2);
  const TfLiteEvalTensor* bias = node->inputs->size == 4 ? GetEvalInput(context, node, 3) : nullptr;
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int oc = f->dims->data[0], fh = f->dims->data[1], fw = f->dims->data[2], ic = f->dims->data[3];
  const int ih = in->dims->data[1], iw = in->dims->data[2], oh = out->dims->data[1], ow = out->dims->data[2];
  const int sh = p.stride_height, sw = p.stride_width, row = iw * ic;
  npu_conv_t c = {};
  c.in_c = ic, c.out_h = c.s_h = c.s_w = 1, c.out_step = sw * oc;
  c.in_off = d.in_off, c.out_off = d.out_off, c.act_min = d.act_min, c.act_max = d.act_max;
  {                                                              // npu_cop does it directly
    npu_conv_t t = c;
    t.in = in->data.int8, t.out = out->data.int8, t.weights = f->data.int8, t.bias = bias ? bias->data.i32 : nullptr, t.mult = d.mult, t.shift = d.shift;
    t.in_h = ih, t.in_w = iw, t.out_h = oh, t.out_w = ow, t.out_c = oc, t.k_h = fh, t.k_w = fw, t.up_h = sh, t.up_w = sw, t.pad_t = d.pad.height, t.pad_l = d.pad.width, t.out_step = 0;
    if (npu_conv(&t) == 0) return true;
  }
  const auto range = [&](int y, int rows, int* first) {          // input rows under the kernels of output rows y .. y + rows
    const int lo = (y + d.pad.height) / sh - (fh - 1) / sh - 1, hi = (y + rows - 1 + d.pad.height) / sh;
    *first = lo > 0 ? Min(lo, ih - 1) : 0;
    return Min(hi, ih - 1) - *first + 1;
  };
  return ByRows(in->data.int8, row, out->data.int8, oh, ow * oc, 1, range, [&](const int8_t* src, int first, int8_t* dst, int y, int rows) {
    for (int ry = 0; ry < sh; ry++)
      for (int rx = 0; rx < sw; rx++) {
        const int my = fh > ry ? (fh - ry + sh - 1) / sh : 1, mx = fw > rx ? (fw - rx + sw - 1) / sw : 1;   // taps; at least one, of zeros
        const int filter = my * mx * ic, fit = NPU_STAGE_BYTES / filter, step = fit < 8 ? fit : Min(fit & ~7, 512);
        const int oy0 = y + (((ry - d.pad.height - y) % sh) + sh) % sh, ox0 = ((rx - d.pad.width) % sw + sw) % sw;
        if (oy0 >= y + rows || ox0 >= ow) continue;
        const int jx = (ox0 + d.pad.width) / sw - (mx - 1), from_x = jx > 0 ? jx : 0;    // first input column under the kernel
        c.k_h = my, c.k_w = mx, c.pad_l = from_x - jx, c.in_w = iw - from_x, c.out_w = (ow - ox0 + sw - 1) / sw;
        c.custom_row = 1, c.row_step = row;
        for (int o = 0; o < oc; o += step) {
          const int n = Min(step, oc - o);
          int8_t* w = kStage;
          for (int i = o; i < o + n; i++)
            for (int ty = my - 1; ty >= 0; ty--)
              for (int tx = mx - 1; tx >= 0; tx--, w += ic) {
                const int fy = ry + ty * sh, fx = rx + tx * sw;
                if (fy < fh && fx < fw) memcpy(w, f->data.int8 + ((i * fh + fy) * fw + fx) * ic, size_t(ic));
                else memset(w, 0, size_t(ic));
              }
          c.weights = kStage, c.out_c = n, c.bias = bias ? bias->data.i32 + o : nullptr, c.mult = d.mult + o, c.shift = d.shift + o;
          for (int oy = oy0; oy < y + rows; oy += sh) {
            const int jy = (oy + d.pad.height) / sh - (my - 1), from_y = jy > 0 ? jy : 0;
            c.pad_t = from_y - jy, c.in_h = ih - from_y;
            c.in = src + (from_y - first) * row + from_x * ic;
            c.out = dst + ((oy - y) * ow + ox0) * oc + o;
            if (npu_conv(&c)) return false;
          }
        }
      }
    return true;
  });
}
TfLiteStatus TransposeConvInvoke(TfLiteContext* context, TfLiteNode* node) {
  if (on_invoke) on_invoke(context);
  if (static_cast<const TransposeConvData*>(node->user_data)->npu)
    return Images<TransposeConvFn, 2>(context, node) && !npu_error() ? kTfLiteOk : kTfLiteError;                         // Prepare has checked everything npu_conv can refuse
  if (npu_sync()) return kTfLiteError;
  return NPU_FALLBACK(), CallReference(context, node, tconv_reference.invoke);
}
}  // namespace

TFLMRegistration Sub() { return Wrap<tflite::micro::Register_SUB, SubFn>(); }
TFLMRegistration Mean() { return Wrap<tflite::micro::Register_MEAN, MeanFn>(); }
TFLMRegistration BatchMatMul() { return Wrap<tflite::micro::Register_BATCH_MATMUL, MatMulFn>(); }
TFLMRegistration ResizeBilinear() { return Wrap<tflite::micro::Register_RESIZE_BILINEAR, Images<BilinearFn>>(); }
TFLMRegistration Softmax() { return Wrap<tflite::micro::Register_SOFTMAX, SoftmaxFn>(); }
TFLMRegistration SquaredDifference() { return Wrap<tflite::micro::Register_SQUARED_DIFFERENCE, SquaredDifferenceFn>(); }
TFLMRegistration TransposeConv() {
  tconv_reference = tflite::micro::Register_TRANSPOSE_CONV();
  return tflite::micro::RegisterOp(TransposeConvInit, TransposeConvPrepare, TransposeConvInvoke);
}
}  // namespace npu
