// SPDX-License-Identifier: Apache-2.0
// For tb_kernels.cpp: a FakeMicroContext in which, as in the interpreter, a tensor has one TfLiteEvalTensor that kernels
// may alter for a moment. In a file of its own because TFLite Micro is built without RTTI.
#include <new>
#include "tensorflow/lite/micro/fake_micro_context.h"

namespace {
TfLiteEvalTensor eval[32];
struct Context : tflite::micro::FakeMicroContext {
  using FakeMicroContext::FakeMicroContext;
  TfLiteEvalTensor* GetEvalTensor(int i) override { return &eval[i]; }
};
alignas(16) char place[sizeof(Context)];
}  // namespace

tflite::MicroContext* NewContext(TfLiteTensor* t, int n, tflite::SingleArenaBufferAllocator* a, tflite::micro::MicroGraph* g) {
  for (int i = 0; i < n; i++) eval[i].data.data = t[i].data.data, eval[i].dims = t[i].dims, eval[i].type = t[i].type;
  return new (place) Context(t, a, g);
}
