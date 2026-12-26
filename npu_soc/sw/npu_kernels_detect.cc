// SPDX-License-Identifier: Apache-2.0
// TFLite_Detection_PostProcess (box decoding and non-maximum suppression of SSD / EfficientDet) for a CPU without FPU.
// It returns what the upstream kernel returns, with less work: scores are compared as integers, boxes are taken from a
// heap in order of their score and decoded only then, boxes that do not touch are skipped without floating point, and
// the scratch memory is 8 bytes per box instead of about 1500 (29 MB for EfficientDet-Lite0).
// Boxes and scores may be INT8, which upstream does not accept: model/fix_model.py --int8 removes the DEQUANTIZE in front
// of this operator, and the NPU finds the best score of each box.
// Differences: detections that do not exist are zero instead of undefined, and only boxes that are looked at are
// checked for a positive size. Other modes than "fast" suppression with one class per box use the upstream kernel.
#include <string.h>

#include <algorithm>
#include <cmath>

#include "flatbuffers/flexbuffers.h"
#include "npu_kernels.h"
#include "npu_kernels_util.h"
#include "tensorflow/lite/micro/kernels/internal/reference/dequantize.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace npu {
namespace {
struct Detect {
  void* reference;
  bool fast;
  int max_detections, classes, keys, heap, kept;
  tflite::micro::DequantizationParams quant[2];                  // of INT8 boxes and scores
  float score_threshold, iou_threshold, scale[4];                // scale: y, x, h, w
};
struct Kept { float box[4]; int32_t key[4]; float area; };       // ymin, xmin, ymax, xmax

inline int32_t Key(float f) {                                    // Key(a) < Key(b) exactly if a < b
  int32_t i;
  memcpy(&i, &f, 4);
  return i >= 0 ? i : i == INT32_MIN ? 0 : i ^ INT32_MAX;
}
inline float Value(int32_t key) {
  float f;
  if (key < 0) key ^= INT32_MAX;
  memcpy(&f, &key, 4);
  return f;
}

void* DetectInit(TfLiteContext* context, const char* buffer, size_t length) {
  auto* d = static_cast<Detect*>(context->AllocatePersistentBuffer(context, sizeof(Detect)));
  if (!d) return nullptr;
  d->reference = tflite::Register_DETECTION_POSTPROCESS()->init(context, buffer, length);
  const flexbuffers::Map m = flexbuffers::GetRoot(reinterpret_cast<const uint8_t*>(buffer), length).AsMap();
  d->max_detections = m["max_detections"].AsInt32(), d->classes = m["num_classes"].AsInt32();
  d->fast = !(!m["use_regular_nms"].IsNull() && m["use_regular_nms"].AsBool()) && Min(int(m["max_classes_per_detection"].AsInt32()), d->classes) == 1;
  d->score_threshold = m["nms_score_threshold"].AsFloat(), d->iou_threshold = m["nms_iou_threshold"].AsFloat();
  const char* const names[] = {"y_scale", "x_scale", "h_scale", "w_scale"};
  for (int i = 0; i < 4; i++) d->scale[i] = m[names[i]].AsFloat();
  return d;
}

TfLiteStatus DetectPrepare(TfLiteContext* context, TfLiteNode* node) {
  auto* d = static_cast<Detect*>(node->user_data);
  TF_LITE_ENSURE(context, d && node->inputs->size == 3 && node->outputs->size == 4);
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  // Converted models often do not say how large the outputs are; the upstream kernel then writes past their buffers.
  for (int i = 0; i < 4; i++) {
    TfLiteTensor* out = mc->AllocateTempOutputTensor(node, i);
    TF_LITE_ENSURE(context, out != nullptr);
    const size_t need = i == 3 ? 4 : size_t(d->max_detections) * (i == 0 ? 16 : 4);
    if (out->bytes < need) MicroPrintf("detection output %d has %d bytes, needs %d: run npu_soc/model/fix_model.py", i, int(out->bytes), int(need));
    const bool ok = out->bytes >= need;
    mc->DeallocateTempTfLiteTensor(out);
    TF_LITE_ENSURE(context, ok);
  }
  TfLiteTensor *boxes = mc->AllocateTempInputTensor(node, 0), *scores = mc->AllocateTempInputTensor(node, 1);
  TF_LITE_ENSURE(context, boxes && scores && boxes->dims->size == 3 && scores->dims->size == 3);
  const int n = boxes->dims->data[1], offset = scores->dims->data[2] - d->classes;
  const auto known = [d](const TfLiteTensor* t) { return t->type == kTfLiteFloat32 || (t->type == kTfLiteInt8 && d->fast); };
  const bool ok = known(boxes) && known(scores) && scores->dims->data[1] == n && boxes->dims->data[2] >= 4 &&
                  boxes->dims->data[0] == 1 && scores->dims->data[0] == 1 && (offset == 0 || offset == 1) && d->max_detections >= 0 &&
                  d->iou_threshold > 0 && d->iou_threshold <= 1;
  d->quant[0].scale = boxes->params.scale, d->quant[0].zero_point = boxes->params.zero_point;
  d->quant[1].scale = scores->params.scale, d->quant[1].zero_point = scores->params.zero_point;
  mc->DeallocateTempTfLiteTensor(boxes);
  mc->DeallocateTempTfLiteTensor(scores);
  TF_LITE_ENSURE(context, ok);
  if (!d->fast) return CallReference(context, node, tflite::Register_DETECTION_POSTPROCESS()->prepare);
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, size_t(n) * 4, &d->keys));
  TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(context, size_t(n) * 4, &d->heap));
  return context->RequestScratchBufferInArena(context, size_t(d->max_detections + 1) * sizeof(Kept), &d->kept);
}

TfLiteStatus DetectInvoke(TfLiteContext* context, TfLiteNode* node) {
  const auto& d = *static_cast<const Detect*>(node->user_data);
  if (!d.fast) return NPU_FALLBACK(), CallReference(context, node, tflite::Register_DETECTION_POSTPROCESS()->invoke);
  const TfLiteEvalTensor *boxes = GetEvalInput(context, node, 0), *scores = GetEvalInput(context, node, 1), *anchors = GetEvalInput(context, node, 2);
  auto *keys = static_cast<int32_t*>(context->GetScratchBuffer(context, d.keys)), *heap = static_cast<int32_t*>(context->GetScratchBuffer(context, d.heap));
  auto* kept = static_cast<Kept*>(context->GetScratchBuffer(context, d.kept));
  const int n = boxes->dims->data[1], width = boxes->dims->data[2], columns = scores->dims->data[2];

  const int skip = columns - d.classes;                          // the background class
  const bool small = scores->type == kTfLiteInt8;
  const auto real = [&](const TfLiteEvalTensor* t, int i, int k) {
    float f;
    const auto one = tflite::micro::RuntimeShape(1, 1);
    if (t->type == kTfLiteFloat32) return t->data.f[i];
    return tflite::micro::reference_ops::Dequantize(d.quant[k], one, t->data.int8 + i, one, &f), f;
  };
  int32_t threshold = Key(d.score_threshold);
  if (small) {
    int32_t q = -128;                                            // the lowest INT8 score that reaches the threshold
    float f;
    const auto one = tflite::micro::RuntimeShape(1, 1);
    for (; q < 128; q++) {
      const int8_t v = int8_t(q);
      tflite::micro::reference_ops::Dequantize(d.quant[1], one, &v, one, &f);
      if (f >= d.score_threshold) break;
    }
    threshold = q;
  }
  int8_t* const top = reinterpret_cast<int8_t*>(npu_stage);
  bool npu = small;
  for (int i = 0; i < n; i++) {                                  // best score of every box
    const int at = i % NPU_STAGE_BYTES;
    int32_t best;
    if (npu && at == 0) npu = RowMaxima(scores->data.int8 + i * columns + skip, d.classes, columns, Min(n - i, NPU_STAGE_BYTES), top);
    if (npu) {
      best = top[at];
    } else if (small) {
      const int8_t* row = scores->data.int8 + i * columns + skip;
      best = row[0];
      for (int k = 1; k < d.classes; k++) best = row[k] > best ? row[k] : best;
    } else {
      const float* row = scores->data.f + i * columns + skip;
      best = Key(row[0]);
      for (int k = 1; k < d.classes; k++) best = std::max(best, Key(row[k]));
    }
    keys[i] = best;
  }
  if (npu_error()) return kTfLiteError;
  const auto after = [keys](int a, int b) { return keys[a] != keys[b] ? keys[a] < keys[b] : a > b; };

  float *out_boxes = GetEvalOutput(context, node, 0)->data.f, *out_classes = GetEvalOutput(context, node, 1)->data.f, *out_scores = GetEvalOutput(context, node, 2)->data.f;
  memset(out_boxes, 0, size_t(d.max_detections) * 16);
  memset(out_classes, 0, size_t(d.max_detections) * 4);
  memset(out_scores, 0, size_t(d.max_detections) * 4);
  int found = 0;
  // Usually the first few hundred boxes are enough, so INT8 scores are taken in bands of at least 500 boxes.
  int count[256] = {};
  if (small) for (int i = 0; i < n; i++) count[keys[i] + 128]++;
  for (int32_t high = INT32_MAX, low; high >= threshold && found < d.max_detections; high = low - 1) {
  low = threshold;
  if (small) {
    low = Min(high, 127);
    for (int sum = count[low + 128]; low > threshold && sum < 500;) sum += count[--low + 128];
  }
  int size = 0;
  for (int i = 0; i < n; i++)
    if (keys[i] >= low && keys[i] <= high) heap[size++] = i;
  std::make_heap(heap, heap + size, after);
  while (size && found < d.max_detections) {
    std::pop_heap(heap, heap + size, after);
    const int i = heap[--size];
    const float e[4] = {real(boxes, i * width, 0), real(boxes, i * width + 1, 0), real(boxes, i * width + 2, 0), real(boxes, i * width + 3, 0)};
    const float* a = anchors->data.f + i * 4;
    Kept& k = kept[found];
    for (int j = 0; j < 2; j++) {
      const float center = float(double(e[j]) / double(d.scale[j]) * double(a[2 + j]) + double(a[j]));
      const float half = float(0.5 * std::exp(double(e[2 + j]) / double(d.scale[2 + j])) * double(a[2 + j]));
      k.box[j] = center - half, k.box[2 + j] = center + half;
    }
    for (int j = 0; j < 4; j++) k.key[j] = Key(k.box[j]);
    TF_LITE_ENSURE(context, k.key[0] < k.key[2] && k.key[1] < k.key[3]);
    k.area = (k.box[2] - k.box[0]) * (k.box[3] - k.box[1]);
    bool keep = true;
    for (int j = 0; j < found && keep; j++) {
      const Kept& o = kept[j];
      const int32_t top = std::max(o.key[0], k.key[0]), left = std::max(o.key[1], k.key[1]), bottom = std::min(o.key[2], k.key[2]), right = std::min(o.key[3], k.key[3]);
      if (bottom <= top || right <= left || o.area <= 0 || k.area <= 0) continue;                                    // they do not touch
      const float common = (Value(bottom) - Value(top)) * (Value(right) - Value(left));
      keep = !(common / (o.area + k.area - common) > d.iou_threshold);
    }
    if (!keep) continue;
    memcpy(out_boxes + 4 * found, k.box, 16);
    const int row = i * columns + skip;
    int label = 0;                                               // the first class with this score
    while ((small ? scores->data.int8[row + label] : Key(scores->data.f[row + label])) != keys[i]) label++;
    out_classes[found] = float(label), out_scores[found] = real(scores, row + label, 1);
    found++;
  }
  if (low == INT32_MIN) break;
  }
  GetEvalOutput(context, node, 3)->data.f[0] = float(found);
  return kTfLiteOk;
}
}  // namespace

TFLMRegistration* DetectionPostprocess() {
  static TFLMRegistration r = tflite::micro::RegisterOp(DetectInit, DetectPrepare, DetectInvoke);
  return &r;
}
}  // namespace npu
