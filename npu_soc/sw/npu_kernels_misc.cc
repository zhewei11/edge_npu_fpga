// SPDX-License-Identifier: Apache-2.0
// PRELU, MAXIMUM / MINIMUM, the conversions QUANTIZE, DEQUANTIZE and CAST, FLOOR_DIV / FLOOR_MOD of INT32, and
// UNIDIRECTIONAL_SEQUENCE_LSTM.
#include <string.h>

#include "npu_kernels.h"
#include "npu_kernels_util.h"
#include "tensorflow/lite/micro/kernels/dequantize.h"
#include "tensorflow/lite/micro/kernels/internal/common.h"
#include "tensorflow/lite/micro/kernels/internal/reference/dequantize.h"
#include "tensorflow/lite/micro/kernels/internal/reference/quantize.h"
#include "tensorflow/lite/micro/kernels/lstm_eval.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/prelu.h"
#include "tensorflow/lite/micro/kernels/quantize.h"

namespace npu {
using tflite::micro::MultiplyByQuantizedMultiplier;
namespace {
int8_t* const kStage = reinterpret_cast<int8_t*>(npu_stage);

// out = f(max(x, 0)) + g(alpha * min(x, 0)). One of the two is zero, so both can be rounded and clamped before the sum:
// two table look-ups, a product and a sum per value. Without per-channel slopes, a single table does it.
bool PreluFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& p = *static_cast<const tflite::micro::PreluParams*>(node->user_data);
  const TfLiteEvalTensor *in = GetEvalInput(context, node, 0), *alpha = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  uint32_t addr;
  const int n = Size(out), unit = Size(alpha);
  if (in->type != kTfLiteInt8 || Size(in) != n || npu_addr(npu_stage, &addr)) return false;
  for (int i = alpha->dims->size - 1, k = in->dims->size - 1, s = 1; s < unit; i--, k--) {        // slopes per channel, or per column, ..
    if (i < 0 || k < 0 || alpha->dims->data[i] != in->dims->data[k]) return false;
    s *= alpha->dims->data[i];
  }
  const auto clamp = [](int32_t v) { return v < -128 ? -128 : v > 127 ? 127 : v; };
  static int32_t positive[256] NPU_DMA, negative[256] NPU_DMA;
  for (int i = -128; i < 128; i++) {
    const int32_t x = i + p.input_offset;
    positive[uint8_t(i)] = clamp((x > 0 ? MultiplyByQuantizedMultiplier(x, p.output_multiplier_1, p.output_shift_1) : 0) + p.output_offset);
    negative[uint8_t(i)] = x < 0 ? i : -p.input_offset;
    if (unit == 1 && x < 0)
      positive[uint8_t(i)] = clamp(MultiplyByQuantizedMultiplier(x * (alpha->data.int8[0] + p.alpha_offset), p.output_multiplier_2, p.output_shift_2) + p.output_offset);
  }
  if (unit == 1) return npu_lut(in->data.int8, out->data.int8, n, positive) == 0;
  if (unit <= NPU_STAGE_BYTES && n % unit == 0) {                                                   // npu_cop: one pass
    const int room = Min(NPU_STAGE_BYTES < 4096 ? NPU_STAGE_BYTES : 4096, n), slopes = unit > room ? unit : room / unit * unit;
    memcpy(kStage, alpha->data.int8, size_t(unit));
    for (int have = unit; have < slopes; have *= 2) memcpy(kStage + have, kStage, size_t(Min(have, slopes - have)));
    npu_add_t t = {};
    t.a = in->data.int8, t.b = kStage, t.out = out->data.int8, t.len = n, t.a_off = p.input_offset, t.b_off = p.alpha_offset, t.out_off = p.output_offset;
    t.a_mult = p.output_multiplier_1, t.a_shift = p.output_shift_1, t.out_mult = p.output_multiplier_2, t.out_shift = p.output_shift_2;
    t.act_min = -128, t.act_max = 127;
    if (!npu_prelu(&t, unit, slopes)) return true;
  }
  Together jobs;
  const int part = (NPU_STAGE_BYTES / 3 - 8) / unit * unit;
  if (!part) return false;
  int8_t *const slopes = kStage, *const a = kStage + NPU_STAGE_BYTES / 3 / 8 * 8, *const b = a + (a - kStage);
  memcpy(slopes, alpha->data.int8, size_t(unit));
  const int reps = Min(part, n) / unit;
  if (reps > 1 && npu_copy(slopes, slopes + unit, unit, reps - 1, 0, unit)) return false;
  for (int i = 0; i < n; i += part) {
    const int len = Min(part, n - i);
    Work scope;
    const int8_t* x = npu_view(in->data.int8 + i, uint32_t(len));
    if (!x || npu_lut(x, a, len, negative)) return false;
    npu_add_t t = {};
    t.a = a, t.b = slopes, t.out = b, t.len = len, t.a_off = p.input_offset, t.b_off = p.alpha_offset, t.out_off = p.output_offset;
    t.out_mult = p.output_multiplier_2, t.out_shift = p.output_shift_2, t.act_min = -128, t.act_max = 127;
    if (npu_mul(&t) || npu_lut(x, a, len, positive)) return false;
    t.b = b, t.out = out->data.int8 + i, t.a_off = -p.output_offset, t.b_off = 0, t.out_off = 0;
    t.a_mult = t.b_mult = t.out_mult = 1 << 30, t.a_shift = t.b_shift = t.out_shift = 1;          // a + b - offset
    if (npu_add(&t)) return false;
  }
  return true;
}

template <bool kMax>
bool ExtremeFn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int n = Size(out);
  if (out->type != kTfLiteInt8) return false;
  if (Size(a) == 1) { const TfLiteEvalTensor* t = a; a = b, b = t; }
  if (Size(a) != n || (Size(b) != 1 && Size(b) != n)) return false;
  const int8_t *x = a->data.int8, *y = b->data.int8;
  int8_t* o = out->data.int8;
  if (Size(b) == 1) {
    static int32_t table[256] NPU_DMA;
    for (int i = -128; i < 128; i++) table[uint8_t(i)] = (i > *y) == kMax ? i : *y;
    if (n >= 256 && !npu_lut(x, o, n, table)) return true;
    for (int i = 0; i < n; i++) o[i] = int8_t(table[uint8_t(x[i])]);
  } else {
    for (int i = 0; i < n; i++) o[i] = (x[i] > y[i]) == kMax ? x[i] : y[i];
  }
  return true;
}

// ---- FLOAT32 without an FPU: a value costs hundreds to thousands of cycles, but few different ones occur behind
// quantized layers. So remember the last results.
template <class T, class F>
void Remember(const float* in, T* out, int n, F compute) {
  constexpr int kSlots = 2048;
  static_assert((kSlots + 4) * (4 + sizeof(T)) <= NPU_STAGE_BYTES, "");
  const uint32_t* x = reinterpret_cast<const uint32_t*>(in);
  uint32_t* const key = reinterpret_cast<uint32_t*>(npu_stage);
  T* const value = reinterpret_cast<T*>(npu_stage + 4 * (kSlots + 4));
  const auto convert = [&](uint32_t bits) {
    float f;
    memcpy(&f, &bits, 4);
    return compute(f);
  };
  memset(key, 0, 4 * (kSlots + 4));                              // 0: free place
  const T zero = convert(0);
  for (int i = 0; i < n; i++) {
    const uint32_t bits = x[i];
    if (bits == 0) { out[i] = zero; continue; }
    uint32_t h = (bits * 0x9E3779B1u) >> 21;
    const uint32_t last = h + 3;
    while (key[h] != bits && key[h] != 0 && h < last) h++;
    if (key[h] != bits) value[h] = convert(bits), key[h] = bits;
    out[i] = value[h];
  }
}

template <TFLMRegistration (*Upstream)()>
TfLiteStatus FloatUnary(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int n = Size(out);
  static TfLiteStatus (*const reference)(TfLiteContext*, TfLiteNode*) = Upstream().invoke;
  if (in->type != kTfLiteFloat32 || out->type != kTfLiteFloat32 || n < 2048) return reference(context, node);
  TfLiteEvalTensor *x = const_cast<TfLiteEvalTensor*>(in), one_in = *in, one_out = *out;
  int dims[2] = {1, 1};
  TfLiteStatus status = kTfLiteOk;
  Remember(one_in.data.f, one_out.data.f, n, [&](float f) {      // the reference kernel on tensors of one element
    float r = 0;
    x->data.f = &f, x->dims = reinterpret_cast<TfLiteIntArray*>(dims), out->data.f = &r, out->dims = x->dims;
    if (reference(context, node) != kTfLiteOk) status = kTfLiteError;
    return r;
  });
  *x = one_in, *out = one_out;
  return status;
}

// ---- conversions
TfLiteStatus (*quantize_reference)(TfLiteContext*, TfLiteNode*);
bool QuantizeFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::OpDataQuantizeReference*>(node->user_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int n = Size(out);
  if (in->type == kTfLiteInt8 && out->type == kTfLiteInt8)
    return npu_requant(in->data.int8, out->data.int8, n, -d.input_zero_point, d.quantization_params.zero_point, d.requantize_output_multiplier,
                       d.requantize_output_shift) == 0;
  if (in->type != kTfLiteFloat32 || out->type != kTfLiteInt8) return ByTable(context, node, quantize_reference);
  const auto one = tflite::micro::RuntimeShape(1, 1);
  Remember(in->data.f, out->data.int8, n, [&](float f) {
    int8_t q;
    tflite::micro::reference_ops::AffineQuantize(d.quantization_params, one, &f, one, &q);
    return q;
  });
  return true;
}

bool DequantizeFn(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const tflite::micro::DequantizeOpData*>(node->user_data);
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int n = Size(out);
  if ((in->type != kTfLiteInt8 && in->type != kTfLiteUInt8) || out->type != kTfLiteFloat32 || n < 128) return false;
  static float table[256];
  uint8_t ramp[256];
  for (int i = 0; i < 256; i++) ramp[i] = uint8_t(i);
  const auto shape = tflite::micro::RuntimeShape(1, 256);
  if (in->type == kTfLiteInt8) tflite::micro::reference_ops::Dequantize(d.quantization_params, shape, reinterpret_cast<int8_t*>(ramp), shape, table);
  else tflite::micro::reference_ops::Dequantize(d.quantization_params, shape, ramp, shape, table);
  for (int i = 0; i < n; i++) out->data.f[i] = table[in->data.uint8[i]];
  return true;
}

// The reference kernel has no UINT8 input, which models that take a camera image start with.
bool CastFn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int n = Size(out);
  const uint8_t* x = in->data.uint8;
  if (in->type != kTfLiteUInt8) return false;
  if (out->type == kTfLiteFloat32) {
    static float table[256];
    if (table[1] == 0) for (int i = 0; i < 256; i++) table[i] = float(i);
    for (int i = 0; i < n; i++) out->data.f[i] = table[x[i]];
  } else if (out->type == kTfLiteInt32) {
    for (int i = 0; i < n; i++) out->data.i32[i] = x[i];
  } else {
    return false;
  }
  return true;
}

// ---- UNIDIRECTIONAL_SEQUENCE_LSTM with INT8 activations and weights: the eight matrix products of a step on the NPU,
// the INT16 arithmetic between them on the CPU as in lstm_eval.h.
namespace lstm = tflite::micro::lstm_internal;
struct Lstm {
  tflite::micro::OpDataLSTM* reference;
  int32_t* fixed[8];             // per matrix and row: bias + zero point * sum of the weights
  int matrices;                  // scratch buffer for a copy of matrices in external memory, or -1
  bool ready;
};
TFLMRegistration lstm_reference;
constexpr int kInputWeights[4] = {2, 1, 3, 4}, kStateWeights[4] = {6, 5, 7, 8}, kBias[4] = {13, 12, 14, 15};   // forget, input, cell, output
constexpr int kMaxState = 1024;

void* LstmInit(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<Lstm*>(context->AllocatePersistentBuffer(context, sizeof(Lstm)));
  if (d) d->reference = static_cast<tflite::micro::OpDataLSTM*>(lstm_reference.init(context, buffer, length)), d->ready = false, d->matrices = -1, d->fixed[0] = nullptr;
  return d;
}

TfLiteStatus LstmPrepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<Lstm*>(node->user_data);
  TF_LITE_ENSURE_STATUS(CallReference(context, node, lstm_reference.prepare));
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor *in = mc->AllocateTempInputTensor(node, 0), *w = mc->AllocateTempInputTensor(node, 2);
  const auto& size = d->reference->size_info;
  uint32_t addr;
  if (in->type == kTfLiteInt8 && w->type == kTfLiteInt8 && npu_addr(npu_stage, &addr) == 0 && size.state_dimension <= kMaxState &&
      size.input_dimension <= 1024) {
    for (int32_t*& f : d->fixed) f = static_cast<int32_t*>(context->AllocatePersistentBuffer(context, size_t(size.state_dimension) * 4));
    if (npu_is_ext(w->data.data) && size.time_steps > 1)            // worth a copy if every matrix is used several times
      TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, size_t(4 * size.state_dimension * (size.input_dimension + size.state_dimension)), &d->matrices));
  }
  mc->DeallocateTempTfLiteTensor(in);
  mc->DeallocateTempTfLiteTensor(w);
  return kTfLiteOk;
}

bool RowSums(const int8_t* w, int rows, int cols, int32_t* out) {
  const int step = npu_is_ext(w) ? NPU_STAGE_BYTES / cols : rows;
  for (int r = 0; r < rows; r += step) {
    const int n = Min(step, rows - r);
    const int8_t* p = npu_is_ext(w) ? npu_stage_in(w + r * cols, uint32_t(n * cols), 0) : w + r * cols;
    if (!p || npu_rowsum(p, n, cols, out + r)) return false;
  }
  return true;
}
bool Product(const int8_t* x, const int8_t* w, int rows, int cols, int32_t* out) {
  const int step = npu_is_ext(w) ? NPU_STAGE_BYTES / cols : rows;
  for (int r = 0; r < rows; r += step) {
    const int n = Min(step, rows - r);
    const int8_t* p = npu_is_ext(w) ? npu_stage_in(w + r * cols, uint32_t(n * cols), 0) : w + r * cols;
    if (!p || npu_matvec(x, p, n, cols, cols, out + r)) return false;
  }
  return true;
}
inline int32_t Clamp16(int32_t v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }

bool LstmFn(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<Lstm*>(node->user_data);
  const auto& op = *d->reference;
  const auto& size = op.size_info;
  if (!d->fixed[0]) return false;
  const int ni = size.input_dimension, ns = size.state_dimension;
  const tflite::micro::GateParameters* gate[4] = {&op.forget_gate_parameters, &op.input_gate_parameters, &op.cell_gate_parameters, &op.output_gate_parameters};
  for (auto* g : gate)
    if (g->input_fc_params.weights_offset || g->recurrent_fc_params.weights_offset) return false;
  const TfLiteEvalTensor* in = GetEvalInput(context, node, 0);
  TfLiteEvalTensor *hidden = tflite::micro::GetMutableEvalInput(context, node, 18), *cell = tflite::micro::GetMutableEvalInput(context, node, 19);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  if (npu_is_ext(hidden->data.data)) return false;
  const int8_t* w[8];
  for (int g = 0; g < 4; g++) {
    const TfLiteEvalTensor *a = GetEvalInput(context, node, kInputWeights[g]), *b = GetEvalInput(context, node, kStateWeights[g]);
    if (!a || !b) return false;                                  // coupled input and forget gate
    w[2 * g] = a->data.int8, w[2 * g + 1] = b->data.int8;
  }
  if (d->matrices >= 0) {
    int8_t* copy = static_cast<int8_t*>(context->GetScratchBuffer(context, d->matrices));
    if (!npu_is_ext(copy))
      for (int i = 0; i < 8; i++) {
        const int n = ns * (i & 1 ? ns : ni);
        if (npu_copy(w[i], copy, n, 1, 0, 0)) return false;
        w[i] = copy, copy += n;
      }
  }
  if (!d->ready) {
    for (int i = 0; i < 8; i++) {
      const auto& p = i & 1 ? gate[i / 2]->recurrent_fc_params : gate[i / 2]->input_fc_params;
      const TfLiteEvalTensor* bias = i & 1 ? nullptr : GetEvalInput(context, node, kBias[i / 2]);
      if (!RowSums(w[i], ns, i & 1 ? ns : ni, d->fixed[i])) return false;
      for (int r = 0; r < ns; r++) d->fixed[i][r] = d->fixed[i][r] * p.input_offset + (bias ? bias->data.i32[r] : 0);
    }
    d->ready = true;
  }
  static int32_t sums[2 * kMaxState] NPU_DMA;                    // of the two products per gate
  const int at_once = Min(4, kMaxState / ns);                    // gates
  int16_t* buffer[4];
  for (int i = 0; i < 4; i++) buffer[i] = static_cast<int16_t*>(context->GetScratchBuffer(context, op.buffer_indices[i]));
  const int32_t one[2] = {1, ns};
  const tflite::micro::RuntimeShape shape(2, one);
  const auto calculate = [&](int g, const int8_t* x, const int8_t* h, int16_t* o) {
    if (g % at_once == 0) {
      Together jobs;
      for (int i = g; i < Min(g + at_once, 4); i++)
        if (!Product(x, w[2 * i], ns, ni, sums + 2 * (i - g) * ns) || !Product(h, w[2 * i + 1], ns, ns, sums + (2 * (i - g) + 1) * ns)) return false;
      if (npu_sync()) return false;
    }
    for (int f = 0; f < 2; f++) {
      const int32_t* const acc = sums + (2 * (g % at_once) + f) * ns;
      const auto& p = f ? gate[g]->recurrent_fc_params : gate[g]->input_fc_params;
      const int32_t *k = d->fixed[2 * g + f], m = p.output_multiplier, lo = p.quantized_activation_min, hi = p.quantized_activation_max;
      const int right = -p.output_shift - 1;                     // as MultiplyByQuantizedMultiplier, from the upper word only
      const int64_t round = right >= 0 && right < 31 ? int64_t(1) << (31 + right) : 0;
      for (int r = 0; r < ns; r++) {
        const int32_t v = acc[r] + k[r];
        int32_t q = (round ? MulHigh(v, m, round, right) : MultiplyByQuantizedMultiplier(v, m, p.output_shift)) + p.output_offset;
        q = q < lo ? lo : q > hi ? hi : q;
        o[r] = int16_t(f ? Clamp16(o[r] + q) : q);
      }
    }
    if (g == 2 && op.cell_gate_nonlinear_type == kTfLiteActTanh) lstm::Tanh(-12, shape, o, shape, o);
    else lstm::Sigmoid(shape, o);
    return true;
  };
  const auto multiply = [&](const tflite::micro::ArithmeticParams& p, const int16_t* a, const int16_t* b, auto* o) {
    const int right = -p.output_shift - 1;
    if (right < 0 || right > 30) return lstm::Mul(shape, p, a, b, o);
    const int64_t round = int64_t(1) << (31 + right);
    for (int i = 0; i < ns; i++) {
      const int32_t v = MulHigh((a[i] + p.input1_offset) * (b[i] + p.input2_offset), p.output_multiplier, round, right) + p.output_offset;
      o[i] = decltype(*o + 0)(v < p.quantized_activation_min ? p.quantized_activation_min : v > p.quantized_activation_max ? p.quantized_activation_max : v);
    }
  };
  const auto& mul = op.inter_gate_parameters;
  for (int n = 0; n < size.batch_size * size.time_steps; n++) {
    const int b = size.time_major ? n % size.batch_size : n / size.time_steps;
    Work scope;
    const int8_t* x = npu_view(in->data.int8 + n * ni, uint32_t(ni));
    int8_t* h = hidden->data.int8 + b * ns;
    int16_t *c = cell->data.i16 + b * ns, *forget = buffer[0], *input = buffer[1], *update = buffer[2];
    if (!x || !calculate(0, x, h, forget) || !calculate(1, x, h, input) || !calculate(2, x, h, update)) return false;
    multiply(mul.forget_cell_mul_params, forget, c, c);
    multiply(mul.input_mul_params, input, update, input);
    for (int i = 0; i < ns; i++) c[i] = int16_t(Clamp16(c[i] + input[i]));
    if (op.cell_state_info.cell_clip > 0) lstm::Clipping(ns, op.cell_state_info, c);
    if (!calculate(3, x, h, input)) return false;
    lstm::Tanh(op.cell_state_info.cell_state_scale_power, shape, c, shape, forget);
    multiply(mul.output_mul_params, forget, input, h);
    memcpy(out->data.int8 + n * ns, h, size_t(ns));
  }
  return true;
}

TfLiteStatus LstmInvoke(TfLiteContext* context, TfLiteNode* node) {
  if (LstmFn(context, node)) return kTfLiteOk;
  return npu_error() ? kTfLiteError : (NPU_FALLBACK(), CallReference(context, node, lstm_reference.invoke));      // after an error the state is half new
}

// Upstream has these for FLOAT32 only; models compute array indices with them (MoveNet: y = index / width).
template <bool kMod>
bool FloorFn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *a = GetEvalInput(context, node, 0), *b = GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = GetEvalOutput(context, node, 0);
  const int n = Size(out), na = Size(a), nb = Size(b);
  if (out->type != kTfLiteInt32 || (na != n && na != 1) || (nb != n && nb != 1)) return false;
  for (int i = 0; i < n; i++) {
    const int32_t x = a->data.i32[na == 1 ? 0 : i], y = b->data.i32[nb == 1 ? 0 : i];
    if (y == 0) return false;                                    // the reference kernel reports an error
    const bool down = x % y != 0 && (x < 0) != (y < 0);
    out->data.i32[i] = kMod ? x % y + (down ? y : 0) : x / y - down;
  }
  return true;
}
}  // namespace

TFLMRegistration Sqrt() { return Unary<tflite::micro::Register_SQRT, FloatUnary<tflite::micro::Register_SQRT>>(); }
TFLMRegistration Exp() { return Unary<tflite::micro::Register_EXP, FloatUnary<tflite::micro::Register_EXP>>(); }
TFLMRegistration Log() { return Unary<tflite::micro::Register_LOG, FloatUnary<tflite::micro::Register_LOG>>(); }
TFLMRegistration Rsqrt() { return Unary<tflite::micro::Register_RSQRT, FloatUnary<tflite::micro::Register_RSQRT>>(); }
TFLMRegistration FloorDiv() { return Wrap<tflite::micro::Register_FLOOR_DIV, FloorFn<false>>(); }
TFLMRegistration FloorMod() { return Wrap<tflite::micro::Register_FLOOR_MOD, FloorFn<true>>(); }
TFLMRegistration Prelu() { return Wrap<tflite::micro::Register_PRELU, PreluFn>(); }
TFLMRegistration Maximum() { return Wrap<tflite::micro::Register_MAXIMUM, ExtremeFn<true>>(); }
TFLMRegistration Minimum() { return Wrap<tflite::micro::Register_MINIMUM, ExtremeFn<false>>(); }
TFLMRegistration Dequantize() { return Wrap<tflite::micro::Register_DEQUANTIZE, DequantizeFn>(); }
TFLMRegistration Cast() { return Wrap<tflite::micro::Register_CAST, CastFn>(); }
TFLMRegistration Quantize() {
  quantize_reference = tflite::micro::Register_QUANTIZE().invoke;
  return Wrap<tflite::micro::Register_QUANTIZE, QuantizeFn>();
}
TFLMRegistration UnidirectionalSequenceLSTM() {
  lstm_reference = tflite::micro::Register_UNIDIRECTIONAL_SEQUENCE_LSTM();
  return tflite::micro::RegisterOp(LstmInit, LstmPrepare, LstmInvoke);
}
}  // namespace npu
