// SPDX-License-Identifier: Apache-2.0
// Tells the driver of npu_cop what it cannot see from single calls: which operators may be computed together, and when a tensor is no longer needed.
// Call Before() and After() around every operator (the interpreter's profiler does that) and Finish() after Invoke(), also after one that has failed.
// One Fuser per interpreter; several models may take turns.
#pragma once
#include <stdint.h>
#include <stdlib.h>

#include "npu.h"
#include "npu_kernels_util.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#ifdef TF_LITE_STRIP_ERROR_STRINGS
#error "This leaves out the calls of the profiler, so nothing would be kept on the chip: right results, but in about twice the time."
#endif

namespace npu {
class Fuser {
 public:
  bool Init(const tflite::Model* model) {
    ops_ = 0, at_ = 0, known_ = false;
    if (model->subgraphs()->size() != 1) return false;                             // control flow: tensors are used in more than one place
    const auto* g = model->subgraphs()->Get(0);
    const int tensors = int(g->tensors()->size()), ops = int(g->operators()->size());
    int* const last = static_cast<int*>(malloc(sizeof(int) * size_t(tensors)));
    if (!last || ops > kOps) return free(last), false;
    for (int t = 0; t < tensors; t++) last[t] = -1;
    for (int i = 0; i < ops; i++) {
      const auto* op = g->operators()->Get(i);
      if (op->inputs()) for (int t : *op->inputs()) if (t >= 0) last[t] = i;
      const tflite::BuiltinOperator code = tflite::micro::GetBuiltinCode(model->operator_codes()->Get(op->opcode_index()));
      ok_[i] = Known(code);
      // Filters, slopes .. that another operator computes: the queue follows tensors, it would not notice that these are read.
      for (unsigned k = code == tflite::BuiltinOperator_ADD || code == tflite::BuiltinOperator_MUL ? 2 : 1; op->inputs() && k < op->inputs()->size(); k++)
        if (const int t = op->inputs()->Get(k); t >= 0 && !Constant(model, g, t)) ok_[i] = false;
    }
    for (int t : *g->outputs()) last[t] = -1;
    used_ = 0;
    for (int i = 0; i < ops; i++) {
      first_[i] = short(used_);
      for (int t = 0; t < tensors; t++) if (last[t] == i && used_ < kDead) {
        if (!Constant(model, g, t) && !g->tensors()->Get(t)->is_variable()) dead_[used_++] = {t, nullptr, 0};
      }
    }
    first_[ops] = short(used_), ops_ = ops;
    on_invoke = [](TfLiteContext* c) { if (now()) now()->Resolve(c); };
    free(last);
    return true;
  }
  void Before() {                                                                  // the host reads the tensors of other operators
    if (at_ < ops_) now() = this, npu_fuse(ok_[at_]);
  }
  void After() {
    if (at_ >= ops_) return;
    if (known_)
    for (int i = first_[at_]; i < first_[at_ + 1]; i++) if (dead_[i].n) npu_dead(dead_[i].p, dead_[i].n);
    at_++;
  }
  int Finish() { return at_ = 0, now() = nullptr, npu_fuse(0); }
  static bool Known(tflite::BuiltinOperator op) {                                  // their kernels call npu_sync() before the host touches a tensor
    switch (op) {
      case tflite::BuiltinOperator_CONV_2D: case tflite::BuiltinOperator_DEPTHWISE_CONV_2D: case tflite::BuiltinOperator_MAX_POOL_2D:
      case tflite::BuiltinOperator_ADD: case tflite::BuiltinOperator_MUL: case tflite::BuiltinOperator_PRELU: case tflite::BuiltinOperator_PAD:
      case tflite::BuiltinOperator_LOGISTIC: case tflite::BuiltinOperator_TANH: case tflite::BuiltinOperator_HARD_SWISH: case tflite::BuiltinOperator_RELU:
      case tflite::BuiltinOperator_RELU6: case tflite::BuiltinOperator_LEAKY_RELU: case tflite::BuiltinOperator_ELU: case tflite::BuiltinOperator_GELU: case tflite::BuiltinOperator_RESIZE_BILINEAR: return true;
      default: return false;
    }
  }

 private:
  static bool Constant(const tflite::Model* model, const tflite::SubGraph* g, int t) {
    const auto* b = model->buffers()->Get(g->tensors()->Get(t)->buffer());
    return b && b->data() && b->data()->size();
  }
  static Fuser*& now() { static Fuser* p; return p; }                              // whose model is being computed
  void Resolve(TfLiteContext* c) {                                                 // the addresses are known since AllocateTensors()
    if (known_) return;
    known_ = true;
    for (int i = 0; i < used_; i++) {
      const TfLiteEvalTensor* e = c->GetEvalTensor(c, dead_[i].tensor);
      size_t bytes = 0;
      if (e && tflite::TfLiteEvalTensorByteLength(e, &bytes) == kTfLiteOk) dead_[i].p = e->data.raw, dead_[i].n = uint32_t(bytes);
    }
  }
  enum { kOps = 1024, kDead = 1536 };
  struct Range { int tensor; const void* p; uint32_t n; } dead_[kDead];
  bool ok_[kOps], known_ = false;
  short first_[kOps + 1];
  int ops_ = 0, at_ = 0, used_ = 0;
};
}  // namespace npu
