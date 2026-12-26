// SPDX-License-Identifier: Apache-2.0
// shared_test seed frames model.tflite ...      (each with <model>.in)
// An application on the simulated coprocessor: several models in one process take turns in random order and share the memory for kept command lists. The NPU
// reaches only what a Linux process would give it (cop_model.h, NPU_DMA_SECTION). In a third of the frames something goes wrong with one of the lists: the
// DRAM answers with an error, the host gives up waiting, or the list does not run at all. Then the frame has to end with an error, and after npu_recover()
// the same frame has to be right. Every output is compared with the same model without the NPU.
//   NO_NPU=id|version: there is something else at the NPU's address, or an NPU that this driver does not know. Everything has to be right without it.
#define COP_HOOKS
#include "cop_model.h"
#include <algorithm>
#include <string>
#include "npu_fuser.h"
#include "npu_kernels.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
double sc_time_stamp() { return 0; }
extern "C" { uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] NPU_DMA __attribute__((aligned(64))); }

static uint8_t* aligned(size_t n) { void* p; return posix_memalign(&p, 64, n + 64) ? (exit(2), nullptr) : static_cast<uint8_t*>(p); }
static uint8_t* load(const std::string& name, size_t* n) {
  FILE* f = fopen(name.c_str(), "rb");
  if (!f) perror(name.c_str()), exit(2);
  fseek(f, 0, SEEK_END), *n = size_t(ftell(f)), rewind(f);
  uint8_t* p = aligned(*n);
  if (fread(p, 1, *n, f) != *n) exit(2);
  return fclose(f), p;
}
struct Hooks : tflite::MicroProfilerInterface {          // the interpreter calls these around every operator
  npu::Fuser fuser;
  uint32_t BeginEvent(const char*) override { return fuser.Before(), 0; }
  void EndEvent(uint32_t) override { fuser.After(); }
};
struct Net {
  std::string name;
  uint8_t *file, *in;
  size_t file_bytes, in_bytes;
  Hooks hooks;
  tflite::MicroInterpreter *npu, *cpu;
  uint32_t lists = 1, frames = 0, errors = 0;
};
[[noreturn]] static void fail(const Net& n, const char* what) { printf("%s, frame %u: %s\n", n.name.c_str(), n.frames, what), exit(1); }
static bool same(const Net& n) {
  for (size_t i = 0; i < n.npu->outputs_size(); i++) if (memcmp(n.npu->output(i)->data.raw, n.cpu->output(i)->data.raw, n.cpu->output(i)->bytes)) return false;
  return true;
}
// One frame on the NPU; true: it reported an error.
static bool frame(Net& n, const std::vector<uint8_t>& in) {
  const uint8_t* from = in.data();
  for (size_t i = 0; i < n.npu->outputs_size(); i++) memset(n.npu->output(i)->data.raw, 0x55, n.npu->output(i)->bytes);          // may be the inputs' memory
  for (size_t i = 0; i < n.npu->inputs_size(); i++) memcpy(n.npu->input(i)->data.raw, from, n.npu->input(i)->bytes), from += n.npu->input(i)->bytes;
  const TfLiteStatus s = n.npu->Invoke();
  return n.hooks.fuser.Finish() || s != kTfLiteOk;
}
int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const unsigned seed = unsigned(atoi(argv[1]));
  const int frames = atoi(argv[2]);
  std::mt19937 rng(seed);
  cop_open(seed % 2, seed);
  const char* const none = getenv("NO_NPU");
  if (none) cop_wrong.reg = none[0] == 'i' ? COP_ID : COP_VERSION, cop_wrong.value = none[0] == 'i' ? 0xffffffffu : cop->rd(COP_VERSION) + (1u << 16);
  if (cop_ready() != !none) return printf("the driver %s this NPU\n", none ? "accepts" : "does not accept"), 1;
  static npu::Resolver<96> ops;
#include MODEL_OPS                                      // the operators of all the models
  enum { LISTS = 1 << 16 };
  auto* const lists = reinterpret_cast<uint64_t*>(aligned(LISTS * 8));
  cop_allow(lists, LISTS * 8);
  npu_replay(lists, LISTS);
  std::vector<Net*> nets;
  for (int i = 3; i < argc; i++) {
    Net& n = *new Net;
    nets.push_back(&n), n.name = argv[i];
    n.file = load(n.name, &n.file_bytes), n.in = load(n.name.substr(0, n.name.size() - 7) + ".in", &n.in_bytes), cop_allow(n.file, n.file_bytes);
    n.name = n.name.substr(n.name.rfind('/') + 1);
    const size_t arena = size_t(24) << 20;
    const auto* model = tflite::GetModel(n.file);
    uint8_t *const a = aligned(arena), *const b = aligned(arena);
    cop_allow(a, arena);
    n.npu = new tflite::MicroInterpreter(model, ops, a, arena, nullptr, &n.hooks), n.cpu = new tflite::MicroInterpreter(model, ops, b, arena);
    if (n.npu->AllocateTensors() != kTfLiteOk) fail(n, "AllocateTensors");
    cop_off = true;
    if (n.cpu->AllocateTensors() != kTfLiteOk) fail(n, "AllocateTensors");
    cop_off = false;
    if (!n.hooks.fuser.Init(model)) fail(n, "Fuser");
  }
  uint32_t faults[FAULTS] = {}, missed = 0;
  for (int f = 0; f < frames; f++) {
    Net& n = *nets[f < int(nets.size()) ? size_t(f) : rng() % nets.size()];
    std::vector<uint8_t> in(n.in, n.in + n.in_bytes);
    const auto type = n.cpu->input(0)->type;
    if (n.cpu->inputs_size() == 1 && (type == kTfLiteInt8 || type == kTfLiteUInt8)) std::rotate(in.begin(), in.begin() + rng() % in.size(), in.end());      // another picture
    const uint8_t* from = in.data();
    for (size_t i = 0; i < n.cpu->inputs_size(); i++) memcpy(n.cpu->input(i)->data.raw, from, n.cpu->input(i)->bytes), from += n.cpu->input(i)->bytes;
    cop_off = true;
    if (n.cpu->Invoke() != kTfLiteOk) fail(n, "the reference failed");
    cop_off = false;
    const uint64_t hits = cop_fault.hits, first = cop->lists;
    if (!none && n.frames && rng() % 3 == 0) cop_fault.in = rng() % n.lists, cop_fault.kind = int(rng() % FAULTS), cop_fault.after = rng() % (cop_fault.kind == FAULT_DRAM ? 3000 : 30000);
    const bool planned = cop_fault.in >= 0;
    const bool error = frame(n, in), happened = cop_fault.hits != hits;
    cop_fault.in = -1;
    if (error && !happened) fail(n, "an error without a reason");
    if (!error && happened) fail(n, "an error was not reported");
    if (error != (npu_error() != 0)) fail(n, "npu_error()");
    missed += planned && !happened;
    if (error) {
      faults[cop_fault.kind]++, n.errors++;
      if (rng() % 2 && !frame(n, in)) fail(n, "computed without npu_recover()");
      if (npu_recover() || npu_error()) fail(n, "npu_recover()");
      if (n.npu->Reset() != kTfLiteOk || n.cpu->Reset() != kTfLiteOk) fail(n, "Reset()");             // models with a state begin again
      from = in.data();
      for (size_t i = 0; i < n.cpu->inputs_size(); i++) memcpy(n.cpu->input(i)->data.raw, from, n.cpu->input(i)->bytes), from += n.cpu->input(i)->bytes;
      cop_off = true, n.cpu->Invoke(), cop_off = false;
      if (frame(n, in)) fail(n, "still an error after npu_recover()");
    } else {
      n.lists = uint32_t(cop->lists - first) + 1;
    }
    if (!same(n)) fail(n, "wrong result");
    n.frames++;
  }
  if (none) return cop->lists ? printf("lists were run\n"), 1 : printf("%s of another NPU: %d frames of %zu models right without it\n", none, frames, nets.size()), 0;
  for (const Net* n : nets) printf("  %-40s %3u frames, %2u with an error, %u lists\n", n->name.c_str(), n->frames, n->errors, n->lists - 1);
  printf("seed %u: %d frames of %zu models right; errors noticed and recovered from: DRAM %u, timeout %u, dead %u (%u planned after the end of a list); %u queues sent again\n", seed, frames, nets.size(),
         faults[FAULT_DRAM], faults[FAULT_TIMEOUT], faults[FAULT_DEAD], missed, npu_fuse_stats.replayed);
  if (cop_refused) return printf("%llu addresses out of the NPU's reach\n", (unsigned long long)cop_refused), 1;
  return 0;
}
