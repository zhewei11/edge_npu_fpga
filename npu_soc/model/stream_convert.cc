// SPDX-License-Identifier: Apache-2.0
// stream_convert out.stream [out.info]     (the .tflite model is linked in: MODEL, MODEL_OPS as in bench.cc; built by sim/run_stream.sh)
//
// Turns a causal INT8 time-series model, exported for a fixed length [1, T, C], into a layer table for sw/stream.c, which computes it hop by hop.
// The model is run once on the PC with the NPU kernels, but on a "driver" that only notes the calls: they contain the exact weights and
// quantisation parameters that TFLite Micro would use. What refers to the length T is then replaced:
//   PAD in front of a convolution         -> history in a ring buffer, silence at the start
//   TRANSPOSE_CONV, stride s, k taps      -> convolution over ceil(k / s) frames with s times as many filters
//   [1, T, W, C] with kernels k x 1       -> W places in every row that share the weights
//   SLICE of the last row before a dense layer -> the dense layer runs on every row, the last one is the model's output
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "npu_cop.h"
#include "npu_kernels.h"
#include "platform.h"
#include "stream.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

extern "C" const unsigned char model_data[], model_data_end[];

[[noreturn]] static void fail(const char* f, ...) {
  va_list a;
  va_start(a, f), fprintf(stderr, "not a causal time-series model: "), vfprintf(stderr, f, a), fprintf(stderr, "\n");
  exit(1);
}

// ---- the driver that takes notes
struct Call { int op; npu_conv_t c; npu_add_t a; const int32_t* table; int32_t copy[256]; std::vector<int8_t> w; std::vector<int32_t> p[3]; };
static std::vector<std::vector<Call>> calls;                     // per operator of the model
static int note(int op, const npu_conv_t* c, const npu_add_t* a, const int32_t* table = nullptr) {
  Call x = {};
  x.op = op, x.table = table;
  if (c) {                                                       // with its parameters: they may be in a buffer that the next operator uses again
    const auto own = [](auto*& from, size_t n, auto& to) { if (from) to.assign(from, from + n), from = to.data(); };
    x.c = *c;
    own(x.c.weights, size_t(c->k_h * c->k_w * c->in_c) * size_t(op == STREAM_DW ? 1 : c->out_c), x.w);
    own(x.c.bias, size_t(c->out_c), x.p[0]), own(x.c.mult, size_t(c->out_c), x.p[1]), own(x.c.shift, size_t(c->out_c), x.p[2]);
  }
  if (a) x.a = *a;
  if (table) memcpy(x.copy, table, sizeof x.copy);
  if (!calls.empty()) calls.back().push_back(std::move(x));
  return 0;
}
extern "C" {
uint32_t npu_busy_cycles;
uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] __attribute__((aligned(16)));
int npu_conv(const npu_conv_t* c) { return note(STREAM_CONV, c, nullptr); }
int npu_dwconv(const npu_conv_t* c) { return note(STREAM_DW, c, nullptr); }
int npu_add(const npu_add_t* a) { return note(STREAM_ADD, nullptr, a); }
int npu_mul(const npu_add_t* a) { return note(STREAM_MUL, nullptr, a); }
int npu_prelu(const npu_add_t*, int, int) { return -1; }           // several simpler steps instead
int npu_lut(const int8_t* in, int8_t* out, int len, const int32_t t[256]) {
  npu_add_t a = {};
  return a.a = in, a.out = out, a.len = len, note(STREAM_LUT, nullptr, &a, t);
}
int npu_requant(const int8_t* in, int8_t* out, int len, int in_off, int out_off, int32_t mult, int shift) {
  npu_add_t a = {};
  a.a = in, a.out = out, a.len = len, a.a_off = in_off, a.out_off = out_off, a.out_mult = mult, a.out_shift = shift;
  return note(STREAM_REQUANT, nullptr, &a);
}
int npu_copy(const int8_t*, int8_t*, int, int, int, int) { return 0; }
int npu_fill(int8_t*, int8_t, int, int, int) { return 0; }
int npu_dwshare(const npu_conv_t*) { return -1; }
int npu_maxpool(const npu_conv_t*) { return -1; }
int npu_avgpool(const npu_conv_t*) { return -1; }
int npu_sumpool(const npu_conv_t*, int32_t*) { return -1; }
int npu_rowsum(const int8_t*, int, int, int32_t*) { return -1; }
int npu_matvec(const int8_t*, const int8_t*, int, int, int, int32_t*) { return -1; }
int npu_matvec_start(const int8_t*, const int8_t*, int, int, int, int32_t*) { return -1; }
int npu_matvec_rows(int) { return 0; }
int npu_wsum(const int8_t*, int, int, int, const int8_t*, int32_t*) { return -1; }
int npu_pin(const void*, uint32_t) { return -1; }
int npu_batch(int) { return 0; }
int npu_fuse(int) { return 0; }
int npu_sync(void) { return 0; }
int npu_error(void) { return 0; }
int npu_recover(void) { return 0; }
void npu_dead(const void*, uint32_t) {}
int npu_widen(const int8_t*, int8_t*, int, int, int, int) { return -1; }
void npu_replay(uint64_t*, uint32_t) {}
int npu_enlarge(const int8_t*, int8_t*, int, int, int, int, int, int) { return -1; }
void npu_finish(void) {}
void npu_set_work(void*, uint32_t) {}
uint32_t npu_work_mark(void) { return 0; }
void npu_work_release(uint32_t) {}
uint32_t npu_work_left(void) { return 0; }
int8_t* npu_work_alloc(uint32_t) { return nullptr; }
int npu_addr(const void*, uint32_t* a) { return *a = 0, 0; }
int npu_is_ext(const void*) { return 0; }
const int8_t* npu_view(const int8_t* p, uint32_t) { return p; }
int8_t* npu_view_out(int8_t* p, uint32_t) { return p; }
int npu_view_store(int8_t*, const int8_t*, uint32_t) { return 0; }
const int8_t* npu_stage_in(const void* p, uint32_t, uint32_t) { return static_cast<const int8_t*>(p); }
int npu_dma_start(void*, const void*, uint32_t) { return -1; }
int npu_dma_store(void*, const void*, uint32_t) { return -1; }
void npu_dma_wait(void) {}
}
struct Notes : tflite::MicroProfilerInterface {                  // tells which operator runs
  uint32_t BeginEvent(const char*) override { return calls.emplace_back(), 0; }
  void EndEvent(uint32_t) override {}
};

// ---- the stream
static std::vector<stream_tensor_t> tensors;                     // rows: numerator of the rate until the end
static std::vector<double> rate;                                 // rows per input row
static std::vector<stream_layer_t> layers;
static std::vector<int8_t> consts;
static int32_t keep(const void* p, size_t n) {
  consts.resize((consts.size() + 63) & ~size_t(63));
  const auto at = int32_t(consts.size());
  return consts.insert(consts.end(), static_cast<const int8_t*>(p), static_cast<const int8_t*>(p) + n), at;
}
static int tensor(uint32_t ch, double r, int32_t zero) { return tensors.push_back({0, ch, 0, zero}), rate.push_back(r), int(tensors.size()) - 1; }

struct View { int id = -1, pad = 0; bool last = false, tail = false; };     // a tensor of the model: a stream, with rows of padding in front, only its last row, or with extra rows at the end

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  static uint8_t arena[64 << 20] __attribute__((aligned(16)));
  static npu::Resolver<64> ops;
#include MODEL_OPS
  static Notes notes;
  const tflite::Model* model = tflite::GetModel(model_data);
  static tflite::MicroInterpreter interp(model, ops, arena, sizeof arena, nullptr, &notes);
  if (interp.AllocateTensors() != kTfLiteOk) fail("AllocateTensors");
  if (interp.inputs_size() != 1 || interp.outputs_size() != 1) fail("%u inputs, %u outputs", unsigned(interp.inputs_size()), unsigned(interp.outputs_size()));
  calls.clear();
  if (interp.Invoke() != kTfLiteOk) fail("Invoke");

  const auto* g = model->subgraphs()->Get(0);
  const auto dims = [&](int t) { const auto* s = g->tensors()->Get(unsigned(t))->shape(); return s ? std::vector<int>(s->begin(), s->end()) : std::vector<int>(); };
  const auto places = [&](int t) { const auto d = dims(t); return d.size() == 4 && d[1] > 1 && d[2] > 1 ? d[2] : 1; };
  const auto chans = [&](int t) { return uint32_t(dims(t).back() * places(t)); };                                               // bytes per row
  const auto steps = [&](int t) { int n = 1; const auto d = dims(t); for (size_t i = 0; i + 1 < d.size(); i++) n *= d[i]; return n / places(t); };
  const auto zero = [&](int t) { const auto* q = g->tensors()->Get(unsigned(t))->quantization(); return q && q->zero_point() && q->zero_point()->size() ? int32_t(q->zero_point()->Get(0)) : 0; };
  const auto scale = [&](int t) { const auto* q = g->tensors()->Get(unsigned(t))->quantization(); return q && q->scale() && q->scale()->size() ? q->scale()->Get(0) : 0.f; };
  const auto constant = [&](int t) { const auto* b = model->buffers()->Get(g->tensors()->Get(unsigned(t))->buffer())->data(); return b ? reinterpret_cast<const int32_t*>(b->data()) : nullptr; };
  std::map<int, View> view;
  const int input = g->inputs()->Get(0), output = g->outputs()->Get(0);
  view[input].id = tensor(chans(input), 1, zero(input));

  for (unsigned i = 0; i < g->operators()->size(); i++) {
    const auto* o = g->operators()->Get(i);
    const auto* c = model->operator_codes()->Get(o->opcode_index());
    const int code = std::max(int(c->builtin_code()), int(c->deprecated_builtin_code()));
    const char* name = tflite::EnumNameBuiltinOperator(tflite::BuiltinOperator(code));
    const int out = o->outputs()->Get(0);
    const auto in = [&](unsigned k) { return o->inputs()->Get(k); };
    const auto from = [&](unsigned k) -> View { const auto f = view.find(in(k)); if (f == view.end()) fail("operator %u, %s: input %u does not depend on the model's input", i, name, k); return f->second; };
    const auto plain = [&](unsigned k) { const View v = from(k); if (v.pad || v.tail) fail("operator %u, %s: its input has padding", i, name); return v; };
    const auto fixed = [&](unsigned k) { if (k < o->inputs()->size() && in(k) >= 0 && !constant(in(k))) fail("operator %u, %s: input %u has to be a constant", i, name, k); };
    const auto only = [&]() -> const Call& { if (calls[i].size() != 1) fail("operator %u, %s: the NPU does not do it in one step", i, name); return calls[i][0]; };
    stream_layer_t l = {};
    l.in2 = l.weights = l.bias = l.mult = l.shift = STREAM_NONE;
    switch (code) {
      case tflite::BuiltinOperator_RESHAPE: case tflite::BuiltinOperator_EXPAND_DIMS: case tflite::BuiltinOperator_SQUEEZE:
        if (chans(in(0)) != chans(out)) fail("operator %u, %s: other channels", i, name);
        view[out] = from(0);
        continue;
      case tflite::BuiltinOperator_PAD: {
        const int32_t* p = constant(in(1));
        const auto d = dims(in(0));
        if (!p || int(d.size()) != 4 && int(d.size()) != 3) fail("operator %u, PAD: not constant", i);
        View v = plain(0);
        const size_t time = d.size() == 4 && d[1] > 1 ? 1 : d.size() - 2;      // time runs along the rows of an image, or along the columns of its only row
        for (size_t k = 0; k < d.size(); k++) if (p[2 * k + 1] || (p[2 * k] && k != time)) fail("operator %u, PAD: only padding before the first time step is causal", i);
        v.pad = p[2 * time], view[out] = v;
        continue;
      }
      case tflite::BuiltinOperator_STRIDED_SLICE: {              // the first rows (of a decoder's output, which is k - s rows longer) or the last row
        View v = from(0);
        const int all = steps(in(0)), n = steps(out);
        const int32_t *begin = constant(in(1)), *stride = constant(in(3));
        const auto d = dims(in(0));
        const unsigned mask = unsigned(o->builtin_options_as_StridedSliceOptions()->begin_mask());
        const size_t t = d.size() == 4 && d[1] > 1 ? 1 : d.size() - 2;
        if (!begin || !stride || chans(in(0)) != chans(out) || stride[t] != 1 || places(in(0)) > 1) fail("operator %u, STRIDED_SLICE", i);
        const int first = mask >> t & 1 ? 0 : begin[t] < 0 ? begin[t] + all : begin[t];
        if (first == 0 && !v.pad) v.tail = false;
        else if (first == all - 1 && n == 1 && !v.pad && !v.tail) v.last = true;
        else fail("operator %u, STRIDED_SLICE: rows %d to %d of %d", i, first, first + n - 1, all);
        view[out] = v;
        continue;
      }
      case tflite::BuiltinOperator_CONV_2D: case tflite::BuiltinOperator_DEPTHWISE_CONV_2D: case tflite::BuiltinOperator_FULLY_CONNECTED: {
        fixed(1), fixed(2);
        const npu_conv_t& q = only().c;
        const View v = from(0);
        const bool dw = calls[i][0].op == STREAM_DW, wide = code != tflite::BuiltinOperator_FULLY_CONNECTED && q.in_h == 1;      // time along the image's rows, or along its columns
        if (v.tail) fail("operator %u, %s: more input rows than a hop has", i, name);
        l.op = calls[i][0].op;
        if (code == tflite::BuiltinOperator_FULLY_CONNECTED) l.k = l.stride = l.dil = 1;
        else {
          if (wide ? q.k_h != 1 : q.in_w != places(in(0)) || q.k_w != 1 || q.s_w > 1 || q.pad_l) fail("operator %u, %s: a 2-D convolution", i, name);
          l.k = wide ? q.k_w : q.k_h, l.stride = wide ? q.s_w : q.s_h, l.dil = std::max(1, wide ? q.dil_w : q.dil_h), l.pad = v.pad + (wide ? q.pad_l : q.pad_t);
        }
        if (l.pad < (l.k - 1) * l.dil + 1 - l.stride) fail("operator %u, %s: kernel %d, dilation %d, stride %d needs %d rows of padding in front, there are %d", i, name, l.k, l.dil, l.stride, (l.k - 1) * l.dil + 1 - l.stride, l.pad);
        if (q.w_step || q.out_step) fail("operator %u, %s: grouped", i, name);
        l.places = wide || code == tflite::BuiltinOperator_FULLY_CONNECTED ? 1 : q.in_w;
        if (uint32_t(q.in_c * l.places) != tensors[size_t(v.id)].ch) fail("operator %u, %s: %d channels at %d places, but the rows have %u bytes", i, name, q.in_c, int(l.places), unsigned(tensors[size_t(v.id)].ch));
        l.in = v.id, l.in_c = q.in_c, l.out_c = q.out_c, l.in_off = q.in_off, l.out_off = q.out_off, l.act_min = q.act_min, l.act_max = q.act_max, l.out_mult = q.u_mult, l.out_shift = q.u_shift;
        const int taps = dw && l.k > 8 ? (l.k + 7) & ~7 : l.k;   // more than 8 taps: the engine works in rows of 8; the taps after the newest are zero
        std::vector<int8_t> w(size_t(dw ? 1 : q.out_c) * size_t(taps * q.in_c));
        for (int f = 0; f < (dw ? 1 : q.out_c); f++) memcpy(&w[size_t(f * taps * q.in_c)], q.weights + f * l.k * q.in_c, size_t(l.k * q.in_c));
        l.k = taps, l.weights = keep(w.data(), w.size());
        if (q.bias) l.bias = keep(q.bias, size_t(q.out_c) * 4);
        if (q.mult) l.mult = keep(q.mult, size_t(q.out_c) * 4), l.shift = keep(q.shift, size_t(q.out_c) * 4);
        l.out = tensor(uint32_t(q.out_c * l.places), rate[size_t(v.id)] / l.stride, zero(out));
        View r;
        r.id = l.out, r.last = v.last, view[out] = r;
        tensors[size_t(v.id)].history = std::max(tensors[size_t(v.id)].history, uint32_t(l.pad));
        break;
      }
      case tflite::BuiltinOperator_TRANSPOSE_CONV: {
        fixed(1), fixed(3);
        const npu_conv_t& q = only().c;
        const View v = plain(2);
        const bool wide = q.in_h == 1;
        const int k = wide ? q.k_w : q.k_h, s = wide ? q.up_w : q.up_h, frames = (k + s - 1) / s, oc = q.out_c, ic = q.in_c;
        if (!s || (wide ? q.k_h != 1 : q.in_w != 1 || q.k_w != 1) || q.pad_l || q.pad_t) fail("operator %u, TRANSPOSE_CONV: not 1-D, or its first rows are cut off", i);
        l.op = STREAM_CONV, l.places = 1, l.in = v.id, l.in_c = ic, l.out_c = s * oc, l.k = frames, l.stride = l.dil = 1, l.pad = frames - 1;
        l.in_off = q.in_off, l.out_off = q.out_off, l.act_min = q.act_min, l.act_max = q.act_max, l.out_mult = q.u_mult, l.out_shift = q.u_shift;
        std::vector<int8_t> w(size_t(s * oc) * size_t(frames * ic));
        std::vector<int32_t> p[3];
        for (int r = 0; r < s; r++) for (int f = 0; f < oc; f++) {
          for (int j = 0; j < frames; j++) {                     // j-th oldest frame
            const int tap = r + (frames - 1 - j) * s;
            if (tap < k) memcpy(&w[size_t(((r * oc + f) * frames + j) * ic)], q.weights + (f * k + tap) * ic, size_t(ic));
          }
          if (q.bias) p[0].push_back(q.bias[f]);
          if (q.mult) p[1].push_back(q.mult[f]), p[2].push_back(q.shift[f]);
        }
        l.weights = keep(w.data(), w.size());
        if (q.bias) l.bias = keep(p[0].data(), p[0].size() * 4);
        if (q.mult) l.mult = keep(p[1].data(), p[1].size() * 4), l.shift = keep(p[2].data(), p[2].size() * 4);
        l.out = tensor(uint32_t(oc), rate[size_t(v.id)] * s, zero(out));
        View r;
        r.id = l.out, r.tail = steps(out) > steps(in(2)) * s, view[out] = r;       // the last k - s rows would need more input
        tensors[size_t(v.id)].history = std::max(tensors[size_t(v.id)].history, uint32_t(l.pad));
        break;
      }
      case tflite::BuiltinOperator_ADD: case tflite::BuiltinOperator_MUL: {
        const Call& q = only();
        const View a = plain(0), b = plain(1);
        if (rate[size_t(a.id)] != rate[size_t(b.id)] || chans(in(0)) != chans(in(1)) || a.last != b.last || q.a.len != steps(out) * int(chans(out))) fail("operator %u, %s: shapes", i, name);
        l.op = q.op, l.in = a.id, l.in2 = b.id, l.in_c = l.out_c = int(chans(out));
        l.in_off = q.a.a_off, l.in2_off = q.a.b_off, l.out_off = q.a.out_off, l.act_min = q.a.act_min, l.act_max = q.a.act_max, l.left_shift = q.a.left_shift;
        l.a_mult = q.a.a_mult, l.b_mult = q.a.b_mult, l.out_mult = q.a.out_mult, l.a_shift = q.a.a_shift, l.b_shift = q.a.b_shift, l.out_shift = q.a.out_shift;
        l.out = tensor(chans(out), rate[size_t(a.id)], zero(out));
        View r = a;
        r.id = l.out, view[out] = r;
        break;
      }
      case tflite::BuiltinOperator_CONCATENATION: {              // channels
        uint32_t at = 0;
        const View a = plain(0);
        const int id = tensor(chans(out), rate[size_t(a.id)], zero(out));
        for (unsigned k = 0; k < o->inputs()->size(); k++) {
          const View v = plain(k);
          if (steps(in(k)) != steps(out) || rate[size_t(v.id)] != rate[size_t(a.id)] || scale(in(k)) != scale(out) || zero(in(k)) != zero(out)) fail("operator %u, CONCATENATION: not along the channels, or it changes the scale", i);
          l.op = STREAM_COPY, l.in = v.id, l.out = id, l.in_c = int(chans(in(k))), l.out_c = int(chans(out)), l.k = int(at), at += chans(in(k));
          layers.push_back(l);
        }
        View r = a;
        r.id = id, view[out] = r;
        continue;
      }
      default: {                                                 // a function of one value
        for (unsigned k = 1; k < o->inputs()->size(); k++) fixed(k);
        if (calls[i].size() != 1 || (calls[i][0].op != STREAM_LUT && calls[i][0].op != STREAM_REQUANT) || calls[i][0].a.len != steps(out) * int(chans(out))) fail("operator %u, %s: not supported", i, name);
        const Call& q = only();
        View v = from(0);
        if (v.tail) v.tail = false;                              // the last rows are cut off later
        else plain(0);
        l.op = q.op, l.in = v.id, l.in_c = l.out_c = int(chans(out));
        if (q.op == STREAM_LUT) l.weights = keep(q.copy, sizeof q.copy);
        else l.in_off = q.a.a_off, l.out_off = q.a.out_off, l.out_mult = q.a.out_mult, l.out_shift = q.a.out_shift;
        l.out = tensor(chans(out), rate[size_t(v.id)], zero(out));
        View r = from(0);
        r.id = l.out, view[out] = r;
      }
    }
    layers.push_back(l);
  }
  for (const auto& [t, v] : view) {                              // every tensor has the time steps that follow from the input's, or something above was misread
    const double want = v.last ? 1 : rate[size_t(v.id)] * steps(input) + v.pad;
    if (v.tail ? steps(t) <= want : steps(t) != want) fail("tensor %d has %d time steps, not %g", t, steps(t), want);
  }
  View end = view.count(output) ? view[output] : View();
  if (end.id < 0 || end.pad || end.tail) fail("the output does not follow the input row by row");
  if (tensors[size_t(end.id)].history) {                         // a layer still needs the output's earlier rows: hand out a copy
    stream_layer_t l = {};
    l.op = STREAM_COPY, l.in = end.id, l.in_c = l.out_c = int(tensors[size_t(end.id)].ch), l.in2 = l.weights = l.bias = l.mult = l.shift = STREAM_NONE;
    end.id = l.out = tensor(tensors[size_t(l.in)].ch, rate[size_t(l.in)], tensors[size_t(l.in)].zero), layers.push_back(l);
  }
  int frame = 1;                                                 // input rows per frame: all tensors then get whole rows
  for (bool ok = false; !ok;) { ok = true; for (double r : rate) if (r * frame != double(int64_t(r * frame))) ok = false, frame++; if (frame > 1 << 16) fail("strides"); }
  for (size_t i = 0; i < tensors.size(); i++) tensors[i].rows = uint32_t(rate[i] * frame);
  if (steps(input) % frame) fail("%d input rows are not a multiple of %d", steps(input), frame);

  stream_file_t f = {STREAM_MAGIC, uint32_t(tensors.size()), uint32_t(layers.size()), uint32_t(consts.size() + 63 & ~size_t(63)), 0, 0, uint32_t(end.id), end.last, scale(input), scale(output)};
  consts.resize(f.consts);
  f.consts_at = uint32_t(sizeof f + tensors.size() * sizeof tensors[0] + layers.size() * sizeof layers[0] + 63) & ~63u;
  FILE* o = fopen(argv[1], "wb");
  if (!o) return perror(argv[1]), 1;
  static const char none[64] = {};
  fwrite(&f, sizeof f, 1, o), fwrite(tensors.data(), sizeof tensors[0], tensors.size(), o), fwrite(layers.data(), sizeof layers[0], layers.size(), o);
  fwrite(none, 1, f.consts_at - (sizeof f + tensors.size() * sizeof tensors[0] + layers.size() * sizeof layers[0]), o), fwrite(consts.data(), 1, consts.size(), o);
  if (fclose(o)) return perror(argv[1]), 1;
  uint32_t history = 0;
  double macs = 0;
  for (const auto& t : tensors) history += t.history * t.ch;
  for (const auto& l : layers) if (l.op <= STREAM_DW) macs += double(tensors[size_t(l.out)].rows * tensors[size_t(l.out)].ch) * l.k * (l.op == STREAM_DW ? 1 : l.in_c);
  printf("stream: %u operators -> %zu layers; a frame = %d input rows -> %u output rows; constants %u bytes, history %u bytes, %.0f MACs per frame\n",
         unsigned(g->operators()->size()), layers.size(), frame, tensors[size_t(end.id)].rows, f.consts, history, macs);
  return 0;
}
extern "C" { const uint32_t plat_clock_hz = 1; void plat_init(void) {} void plat_putc(char c) { putchar(c); } int plat_getc(void) { return -1; } uint32_t plat_cycles(void) { return 0; } }
