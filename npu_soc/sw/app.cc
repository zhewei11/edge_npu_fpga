// SPDX-License-Identifier: Apache-2.0
// Face detection (MediaPipe BlazeFace short range, INT8) on TFLite Micro.
//
// Boots, runs the built-in test image, then serves frames over the UART:
//   host -> 'I' + 128*128*3 bytes RGB888      device -> "face ..." lines and "done ..."
// The same file builds for the PC (npu_soc/sw/host_main.cc) as the bit-exact reference.
#include "common.h"
#include "npu_kernels.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#ifndef ARENA_KB
#define ARENA_KB 472
#endif
#ifndef USE_NPU
#define USE_NPU 1
#endif

namespace {
constexpr int kSize = 128, kAnchors = 896, kMaxCand = 64;
alignas(16) uint8_t arena[ARENA_KB * 1024];

struct Box { float x1, y1, x2, y2, score; };

float Iou(const Box& a, const Box& b) {
  const float w = (a.x2 < b.x2 ? a.x2 : b.x2) - (a.x1 > b.x1 ? a.x1 : b.x1);
  const float h = (a.y2 < b.y2 ? a.y2 : b.y2) - (a.y1 > b.y1 ? a.y1 : b.y1);
  if (w <= 0 || h <= 0) return 0;
  const float i = w * h;
  return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i);
}

float Sigmoid(float x) {  // exp by squaring is accurate enough for a score and avoids libm
  float e = 1 - (x < -20 ? -20 : x > 20 ? 20 : x) / 1024;
  for (int i = 0; i < 10; i++) e *= e;
  return 1 / (1 + e);
}

// Same steps as npu_soc/model/blazeface.py decode(): threshold, anchors, weighted NMS.
int Decode(const TfLiteTensor* reg, const TfLiteTensor* cls) {
  static Box cand[kMaxCand];
  int n = 0, faces = 0;
  const float rs = reg->params.scale, cs = cls->params.scale;
  const int rz = reg->params.zero_point, cz = cls->params.zero_point;
  for (int i = 0; i < kAnchors && n < kMaxCand; i++) {
    if (cls->data.int8[i] < cz) continue;  // logit < 0, score < 0.5
    const int g = i < 512 ? 16 : 8, cell = i < 512 ? i / 2 : (i - 512) / 6, step = kSize / g;
    const int8_t* r = reg->data.int8 + i * 16;
    const float cx = rs * (r[0] - rz) + (cell % g) * step + step / 2, cy = rs * (r[1] - rz) + (cell / g) * step + step / 2;
    const float w = rs * (r[2] - rz) / 2, h = rs * (r[3] - rz) / 2;
    cand[n++] = {cx - w, cy - h, cx + w, cy + h, Sigmoid(cs * (cls->data.int8[i] - cz))};
  }
  for (;;) {
    int best = -1;
    for (int i = 0; i < n; i++)
      if (cand[i].score > 0 && (best < 0 || cand[i].score > cand[best].score)) best = i;
    if (best < 0) return faces;
    const Box b = cand[best];
    Box m = {0, 0, 0, 0, 0};
    for (int i = 0; i < n; i++) {
      Box& c = cand[i];
      if (c.score <= 0 || (i != best && Iou(b, c) <= 0.3f)) continue;
      m.x1 += c.x1 * c.score, m.y1 += c.y1 * c.score, m.x2 += c.x2 * c.score, m.y2 += c.y2 * c.score, m.score += c.score;
      c.score = 0;
    }
    out("face %d %d %d %d score %d\n", int(m.x1 / m.score * 10), int(m.y1 / m.score * 10), int(m.x2 / m.score * 10),
        int(m.y2 / m.score * 10), int(b.score * 1000));   // tenths of a 128x128 pixel, per mille
    faces++;
  }
}
}  // namespace

extern "C" void app_main(void) {
  plat_init();
  out("\nBlazeFace INT8 on TFLite Micro, %s, %u Hz\n", USE_NPU ? "NPU" : "CPU only", unsigned(plat_clock_hz));
  static tflite::MicroMutableOpResolver<8> ops;
#if USE_NPU
  ops.AddConv2D(npu::Conv2D());
  ops.AddDepthwiseConv2D(npu::DepthwiseConv2D());
  ops.AddMaxPool2D(npu::MaxPool2D());
  ops.AddAdd(npu::Add());
  ops.AddQuantize(npu::Quantize());
  ops.AddPad(npu::Pad());
#else
  ops.AddConv2D();
  ops.AddDepthwiseConv2D();
  ops.AddMaxPool2D();
  ops.AddAdd();
  ops.AddQuantize();
  ops.AddPad();
#endif
  ops.AddReshape();
  ops.AddConcatenation();
  static tflite::MicroInterpreter interp(tflite::GetModel(model_data), ops, arena, sizeof arena, nullptr, &profiler);
  uint32_t t = plat_cycles();
  if (interp.AllocateTensors() != kTfLiteOk) {
    out("AllocateTensors failed\n");
    return;
  }
  TfLiteTensor *in = interp.input(0), *reg = interp.output(0), *cls = interp.output(1);
  if (reg->dims->data[2] != 16) { TfLiteTensor* x = reg; reg = cls; cls = x; }
  out("init %u cycles, model %u bytes, arena used %u of %u bytes\n", unsigned(plat_cycles() - t),
      unsigned(model_data_end - model_data), unsigned(interp.arena_used_bytes()), unsigned(sizeof arena));

  for (int frame = 0;; frame++) {
    uint8_t* px = in->data.uint8;
    if (frame == 0) {
      memcpy(px, test_image, kSize * kSize * 3);
    } else {
      int c;
      do { c = plat_getc(); if (c < 0) return; } while (c != 'I');
      for (int i = 0; i < kSize * kSize * 3; i++) px[i] = uint8_t(plat_getc());
    }
    const uint32_t t0 = plat_cycles(), n0 = npu_busy_cycles;
    for (int i = 0; i < kSize * kSize * 3 / 4; i++) reinterpret_cast<uint32_t*>(px)[i] ^= 0x80808080u;  // pixel - 128
    const uint32_t t1 = plat_cycles();
    if (interp.Invoke() != kTfLiteOk) { out("Invoke failed\n"); return; }
    const uint32_t t2 = plat_cycles(), n1 = npu_busy_cycles;
    const int faces = Decode(reg, cls);
    const uint32_t t3 = plat_cycles();
    out("crc reg %08x cls %08x\n", unsigned(crc32(reg->data.raw, reg->bytes)), unsigned(crc32(cls->data.raw, cls->bytes)));
    out("time pre %u infer %u npu %u post %u total %u\n", unsigned(t1 - t0), unsigned(t2 - t1), unsigned(n1 - n0), unsigned(t3 - t2),
        unsigned(t3 - t0));
    if (frame == 0) profiler.Print();
    out("done frame %d faces %d\n", frame, faces);
  }
}
