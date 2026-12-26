// SPDX-License-Identifier: Apache-2.0
// TFLite Micro registrations that run on the NPU when they can and otherwise call the upstream
// reference kernel. Use them as resolver.AddConv2D(npu::Conv2D()) and so on.
#pragma once
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
namespace npu {
extern uint32_t on_cpu;                     // how many times one of these kernels has left its work to the reference kernel: a shape or type that the NPU does not support
TFLMRegistration Conv2D();
TFLMRegistration DepthwiseConv2D();
TFLMRegistration MaxPool2D();
TFLMRegistration Add();
TFLMRegistration Quantize();
TFLMRegistration Pad();
TFLMRegistration FullyConnected();
TFLMRegistration Mul();
TFLMRegistration AveragePool2D();
// Any operator whose INT8 output element depends on one INT8 input element (LOGISTIC, TANH, HARD_SWISH,
// LEAKY_RELU, ELU, ...): the reference kernel fills a 256-entry table, the NPU applies it.
TFLMRegistration Logistic();
TFLMRegistration Tanh();
TFLMRegistration HardSwish();
TFLMRegistration LeakyRelu();
TFLMRegistration Elu();
TFLMRegistration Relu();
TFLMRegistration Relu6();
// npu_kernels_copy.cc: data movement, any element type
TFLMRegistration Pack();
TFLMRegistration Unpack();
TFLMRegistration Split();
TFLMRegistration SplitV();
TFLMRegistration Slice();
TFLMRegistration StridedSlice();            // strides > 0
TFLMRegistration DepthToSpace();
TFLMRegistration SpaceToDepth();
TFLMRegistration SpaceToBatchNd();
TFLMRegistration BatchToSpaceNd();
TFLMRegistration PadV2();
// npu_kernels_misc.cc
TFLMRegistration Prelu();
TFLMRegistration Maximum();                 // CPU, or a table if one operand is a scalar
TFLMRegistration Minimum();
TFLMRegistration Dequantize();              // CPU with tables
TFLMRegistration Cast();                    // the same; also accepts UINT8
TFLMRegistration Sqrt();                    // INT8: a table; FLOAT32: CPU, remembers recent values
TFLMRegistration Exp();
TFLMRegistration Log();
TFLMRegistration Rsqrt();
TFLMRegistration FloorDiv();                // CPU, adds INT32
TFLMRegistration FloorMod();
TFLMRegistration UnidirectionalSequenceLSTM();
// npu_kernels_detect.cc, for AddCustom("TFLite_Detection_PostProcess", ..); CPU without floating point where possible
TFLMRegistration* DetectionPostprocess();
// npu_kernels_tensor.cc: the operators around the convolutions of U-Nets and transformers
TFLMRegistration TransposeConv();
TFLMRegistration ResizeNearestNeighbor();   // x2, x4, ...
TFLMRegistration ResizeBilinear();          // x2, x4, x8 on the NPU; other sizes on the CPU
TFLMRegistration Concatenation();
TFLMRegistration Transpose();
TFLMRegistration Mean();
TFLMRegistration Sub();
TFLMRegistration BatchMatMul();
TFLMRegistration Softmax();                 // CPU with tables
TFLMRegistration SquaredDifference();       // CPU with tables
TFLMRegistration Gelu();        // not in TFLite Micro: INT8 only, same table as TensorFlow Lite

TfLiteStatus ParseGelu(const tflite::Operator* op, tflite::micro::BuiltinDataAllocator* a, void** data);

// MicroMutableOpResolver plus GELU, which upstream does not have, and a replaceable RESIZE_NEAREST_NEIGHBOR.
template <unsigned N>
class Resolver : public tflite::MicroMutableOpResolver<N> {
  using Base = tflite::MicroMutableOpResolver<N>;
  TFLMRegistration gelu_ = Gelu(), nearest_ = {};

 public:
  using Base::AddResizeNearestNeighbor;
  TfLiteStatus AddResizeNearestNeighbor(const TFLMRegistration& r) {
    nearest_ = r, nearest_.builtin_code = tflite::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR;
    return Base::AddResizeNearestNeighbor();
  }
  const TFLMRegistration* FindOp(tflite::BuiltinOperator op) const override {
    const TFLMRegistration* r = Base::FindOp(op);
    return op == tflite::BuiltinOperator_GELU ? &gelu_ : r && nearest_.invoke && op == tflite::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR ? &nearest_ : r;
  }
  const TFLMRegistration* FindOp(const char* op) const override { return Base::FindOp(op); }
  tflite::TfLiteBridgeBuiltinParseFunction GetOpDataParser(tflite::BuiltinOperator op) const override {
    return op == tflite::BuiltinOperator_GELU ? ParseGelu : Base::GetOpDataParser(op);
  }
};
}  // namespace npu
