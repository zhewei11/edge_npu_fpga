// SPDX-License-Identifier: Apache-2.0
// Shared by the NPU kernel files.
#pragma once
#include "npu.h"
#include "npu_kernels.h"
#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

#ifndef NPU_FALLBACK
#define NPU_FALLBACK() ((void)npu::on_cpu++)           // tb_kernels.cpp has a counter of its own
#endif

namespace npu {
using tflite::micro::GetEvalInput;
using tflite::micro::GetEvalOutput;

extern void (*on_invoke)(TfLiteContext*);               // npu_fuser.h: called before every operator below, may be null

// The upstream registration with its invoke replaced. Fn returns true when the work is done. If not, the reference kernel does it, but never after a
// hardware error (npu_error() in npu.h): its inputs may be wrong then.
template <TFLMRegistration (*Upstream)(), bool (*Fn)(TfLiteContext*, TfLiteNode*)>
TFLMRegistration Wrap() {
  static TfLiteStatus (*reference)(TfLiteContext*, TfLiteNode*);
  TFLMRegistration r = Upstream();
  reference = r.invoke;
  r.invoke = [](TfLiteContext* c, TfLiteNode* n) {
    if (on_invoke) on_invoke(c);
    if (Fn(c, n)) return npu_error() ? kTfLiteError : kTfLiteOk;
    return npu_sync() ? kTfLiteError : (NPU_FALLBACK(), reference(c, n));
  };
  return r;
}

inline bool Rank4(const TfLiteEvalTensor* t) { return t->type == kTfLiteInt8 && t->dims->size == 4 && t->dims->data[0] == 1; }
inline int Size(const TfLiteEvalTensor* t) {
  int n = 1;
  for (int i = 0; i < t->dims->size; i++) n *= t->dims->data[i];
  return n;
}

// The kernels for images compute one at a time. A batch (several windows of a signal, both hands ..): one image after the other. in, out: 1 x H x W x C views
inline bool EachImage(TfLiteEvalTensor* in, TfLiteEvalTensor* out, bool (*fn)(TfLiteContext*, TfLiteNode*), TfLiteContext* c, TfLiteNode* n) {
  const int batch = in->dims->size == 4 ? in->dims->data[0] : 1;
  if (batch <= 1) return fn(c, n);
  if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8 || out->dims->size != 4 || out->dims->data[0] != batch) return false;
  const TfLiteEvalTensor in0 = *in, out0 = *out;
  alignas(TfLiteIntArray) uint8_t memory[2][sizeof(TfLiteIntArray) + 4 * sizeof(int)];
  for (int k = 0; k < 2; k++) {
    TfLiteEvalTensor* const t = k ? out : in;
    TfLiteIntArray* const one = reinterpret_cast<TfLiteIntArray*>(memory[k]);
    one->size = 4, one->data[0] = 1;
    for (int i = 1; i < 4; i++) one->data[i] = t->dims->data[i];
    t->dims = one;
  }
  const int x = Size(in), y = Size(out);
  bool ok = true;
  for (int i = 0; i < batch && ok; i++, in->data.int8 += x, out->data.int8 += y) ok = fn(c, n);
  *in = in0, *out = out0;
  return ok;
}
template <bool (*Fn)(TfLiteContext*, TfLiteNode*), int kInput = 0>
bool Images(TfLiteContext* c, TfLiteNode* n) { return EachImage(const_cast<TfLiteEvalTensor*>(GetEvalInput(c, n, kInput)), GetEvalOutput(c, n, 0), Fn, c, n); }

// For kernels with data of their own: its first member is what the reference kernel's init returned.
inline TfLiteStatus CallReference(TfLiteContext* c, TfLiteNode* n, TfLiteStatus (*fn)(TfLiteContext*, TfLiteNode*)) {
  void* mine = n->user_data;
  n->user_data = *static_cast<void**>(mine);
  const TfLiteStatus s = fn(c, n);
  n->user_data = mine;
  return s;
}

// top[i] = the largest of the n values from x + i * step, for i < count (at most NPU_STAGE_BYTES), by the NPU. false: not done
bool RowMaxima(const int8_t* x, int n, int step, int count, int8_t* top);

// For operators whose 1-byte output element depends on one 1-byte input element: a table of 256 results.
bool FillTable(TfLiteContext* c, TfLiteNode* n, TfLiteStatus (*reference)(TfLiteContext*, TfLiteNode*), int8_t* table);   // false: other types
TfLiteStatus ApplyTable(TfLiteContext* c, TfLiteNode* n, const int8_t* table);
bool ByTable(TfLiteContext* c, TfLiteNode* n, TfLiteStatus (*reference)(TfLiteContext*, TfLiteNode*));                   // both; false: not done

// The same with the table made once, in Prepare. Else: what to do with other types (default: the reference kernel).
template <TFLMRegistration (*Upstream)(), TfLiteStatus (*Else)(TfLiteContext*, TfLiteNode*) = nullptr>
TFLMRegistration Unary() {
  struct Data { void* reference; bool ready; int8_t table[256]; };
  static TFLMRegistration up;
  up = Upstream();
  TFLMRegistration r = up;
  r.init = [](TfLiteContext* c, const char* buffer, size_t length) -> void* {
    auto* d = static_cast<Data*>(c->AllocatePersistentBuffer(c, sizeof(Data)));
    if (d) d->reference = up.init ? up.init(c, buffer, length) : nullptr, d->ready = false;
    return d;
  };
  r.prepare = [](TfLiteContext* c, TfLiteNode* n) {
    auto* d = static_cast<Data*>(n->user_data);
    if (up.prepare) TF_LITE_ENSURE_STATUS(CallReference(c, n, up.prepare));
    n->user_data = d->reference;
    d->ready = FillTable(c, n, up.invoke, d->table);
    n->user_data = d;
    return kTfLiteOk;
  };
  r.invoke = [](TfLiteContext* c, TfLiteNode* n) {
    const auto* d = static_cast<const Data*>(n->user_data);
    if (on_invoke) on_invoke(c);
    if (d->ready) return ApplyTable(c, n, d->table);
    TfLiteStatus (*const other)(TfLiteContext*, TfLiteNode*) = Else;
    if (npu_sync()) return kTfLiteError;
    return NPU_FALLBACK(), CallReference(c, n, other ? other : up.invoke);
  };
  return r;
}

inline int Min(int a, int b) { return a < b ? a : b; }
// (x * m + round) >> (32 + shift): 64-bit shifts are slow on a 32-bit CPU, this needs only the upper word.
inline int32_t MulHigh(int32_t x, int32_t m, int64_t round, int shift) { return int32_t((int64_t(x) * m + round) >> 32) >> shift; }
inline int ElementSize(const TfLiteEvalTensor* t) {              // 0: not a type that is simply copied
  switch (t->type) {
    case kTfLiteInt8: case kTfLiteUInt8: case kTfLiteBool: return 1;
    case kTfLiteInt16: return 2;
    case kTfLiteInt32: case kTfLiteFloat32: return 4;
    default: return 0;
  }
}

struct Work {                                                    // returns what was taken from the work area in its scope
  uint32_t mark = npu_work_mark();
  ~Work() { npu_work_release(mark); }
};
struct Together {                                                // the NPU jobs of its scope go into as few command lists as possible, see npu_batch():
  Together() { npu_batch(1); }                                   // npu_sync() before the host reads what they compute or changes what they read
  ~Together() { npu_batch(0); }
};
struct BorrowStage {                                             // the staging area as work area, for kernels that need scratch memory
  bool mine = !npu_work_left() && !npu_is_ext(npu_stage);
  BorrowStage() { if (mine) npu_set_work(npu_stage, NPU_STAGE_BYTES); }
  ~BorrowStage() { if (mine) npu_set_work(nullptr, 0); }
};

// Strided copy; d[0] is the outermost dimension, steps count elements of `size` bytes.
constexpr int kMaxDims = 8;
struct Dim { int n, from, to; };
bool CopyNd(const void* src, void* dst, const Dim* d, int n, int size = 1);

// Calls body(in, first, out, y, n) for output rows y .. y + n with both tensors on the chip: once if they are there,
// otherwise for as many rows (a multiple of unit) as the work area holds. `in` points to input row `first`;
// range(y, n, &first) returns how many input rows are needed. extra: bytes the body takes from the work area per input row;
// partial: the body writes only a part of the output rows, the rest must be kept.
template <class Range, class Body>
bool ByRows(const int8_t* in, int in_row, int8_t* out, int out_rows, int out_row, int unit, Range range, Body body, int extra = 0, bool partial = false) {
  const bool ei = npu_is_ext(in), eo = npu_is_ext(out);
  if (!ei && !eo && !extra) return body(in, 0, out, 0, out_rows);
  const int left = int(npu_work_left()) - 64;
  int first;
  const auto fits = [&](int y, int n) { return range(y, n, &first) * ((ei ? in_row : 0) + extra) + (eo ? n * out_row : 0) <= left; };
  for (int y = 0, n; y < out_rows; y += n) {
    n = out_rows - y;
    if (!fits(y, n)) {                                           // the largest multiple of unit that fits
      int lo = 0, hi = (n - 1) / unit + 1;
      while (hi - lo > 1) (fits(y, (lo + hi) / 2 * unit) ? lo : hi) = (lo + hi) / 2;
      n = lo * unit;
    }
    if (n <= 0) return false;
    Work scope;
    const int rows = range(y, n, &first), at = first;
    const int8_t* i = rows ? npu_view(in + at * in_row, uint32_t(rows * in_row)) : in;
    int8_t* o = partial ? const_cast<int8_t*>(npu_view(out + y * out_row, uint32_t(n * out_row))) : npu_view_out(out + y * out_row, uint32_t(n * out_row));
    if (!i || !o || !body(i, at, o, y, n) || npu_view_store(out + y * out_row, o, uint32_t(n * out_row))) return false;
  }
  return true;
}

// Element-wise operation on two INT8 tensors, one of which may be broadcast along leading or trailing dimensions.
// t holds everything but a, b, out and len; op is npu_add or npu_mul. False: not supported.
bool Elementwise(const TfLiteEvalTensor* a, const TfLiteEvalTensor* b, TfLiteEvalTensor* out, npu_add_t* t, int (*op)(const npu_add_t*));
}  // namespace npu
