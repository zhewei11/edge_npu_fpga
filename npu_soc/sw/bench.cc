// SPDX-License-Identifier: Apache-2.0
// Runs any .tflite model once: MODEL and IMAGE (all input tensors, concatenated) are linked in, or in SDRAM one after the
// other (MODEL_IN_SDRAM, run_zoo.sh).
// Operators the NPU does not have run on the CPU, so every model TFLite Micro supports works.
// The firmware contains only the kernels the model uses (OPS_MODEL=, default MODEL; see the Makefile).
#include <stdlib.h>

#include "common.h"
#include "npu_arena.h"
#include "npu_kernels.h"
#ifdef BENCH_FUSE        // npu_cop: tensors stay on the chip between operators
#include "npu_cop.h"
#include "npu_fuser.h"
#endif
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#ifndef ARENA_KB        // tensor memory on the chip; 0: all that is left
#define ARENA_KB 0
#endif

extern "C" void app_main(void) {
  plat_init();
#ifdef MODEL_IN_SDRAM  // = size of the model at the start of SDRAM, then INPUT_IN_SDRAM bytes of input; MODEL and IMAGE are empty files
  uint32_t dram_bytes = 0;
  const unsigned char *model = plat_dram(&dram_bytes);
  const unsigned model_bytes = MODEL_IN_SDRAM;
#else
  const unsigned char *model = model_data;
  const unsigned model_bytes = unsigned(model_data_end - model_data);
#endif
  uint32_t arena_bytes;
  uint8_t* arena = plat_heap(&arena_bytes);
  if (ARENA_KB && ARENA_KB * 1024u < arena_bytes) arena_bytes = ARENA_KB * 1024u;
  const uint8_t* src = test_image;
#ifdef MODEL_IN_SDRAM  // tensors that do not fit on the chip go behind both
  src = model + ((model_bytes + 15) & ~15u);
  const uint32_t behind = (uint32_t(src - model) + INPUT_IN_SDRAM + 15) & ~15u;
  static npu::ArenaPlanner planner(arena, const_cast<uint8_t*>(model) + behind, dram_bytes - behind);
#else
  static npu::ArenaPlanner planner(arena, nullptr, 0);
#endif
  tflite::MicroAllocator* allocator = tflite::MicroAllocator::Create(arena, arena_bytes, &planner);
  static npu::Resolver<64> ops;
#include MODEL_OPS  // written by model/gen_ops.py from the operators in the model
  static tflite::MicroInterpreter interp(tflite::GetModel(model), ops, allocator, nullptr, &profiler);
  if (interp.AllocateTensors() != kTfLiteOk) {
    out("AllocateTensors failed\ndone\n");
    return;
  }
  out("model %u bytes, arena used %u bytes\n", model_bytes, unsigned(interp.arena_used_bytes() - planner.spare_bytes()));
#ifdef MODEL_IN_SDRAM
  out("tensors in SDRAM %u bytes, work area %u bytes\n", unsigned(planner.ext_used()), unsigned(planner.work_bytes()));
#endif
  const auto load = [&](bool other) {                             // other: a different frame, the same numbers in other places
    const uint8_t* from = src;
    for (size_t i = 0; i < interp.inputs_size(); i++) {
      const size_t n = interp.input(i)->bytes, cut = other ? n / 2 & ~size_t(3) : 0;
      memcpy(interp.input(i)->data.raw, from + cut, n - cut), memcpy(interp.input(i)->data.raw + n - cut, from, cut), from += n;
    }
  };
#ifdef BENCH_FUSE
  static npu::Fuser fuser;
  if (!(getenv("COP_FUSE") && !atoi(getenv("COP_FUSE"))) && fuser.Init(tflite::GetModel(model))) profiler.before = [] { fuser.Before(); }, profiler.after = [] { fuser.After(); };
#endif
#ifndef __riscv
  // COP_FRAMES=n: n - 1 other frames before this one, with the command lists of the first one: nothing of them may be left in the results.
  // The reference runs as many: models with a state (LSTM) give another result each time.
  const int frames = getenv("COP_FRAMES") ? atoi(getenv("COP_FRAMES")) : 1;
#ifdef BENCH_FUSE
  static uint64_t lists[1 << 17] NPU_DMA __attribute__((aligned(64)));
  if (frames > 1) npu_replay(lists, 1 << 17);
#endif
  for (int f = 1; f < frames; f++) {
    const uint32_t before = npu_busy_cycles;
    load(true);
    if (interp.Invoke() != kTfLiteOk) return out("failed\ndone\n");
#ifdef BENCH_FUSE
    if (fuser.Finish()) return out("failed\ndone\n");
#endif
    out("frame %d: %u cycles\n", f, unsigned(npu_busy_cycles - before));
    for (size_t i = 0; i < interp.outputs_size(); i++) memset(interp.output(i)->data.raw, 0x55, interp.output(i)->bytes);
  }
#endif
  load(false);
  profiler.on_cpu = &npu::on_cpu;
  const uint32_t t = plat_cycles(), n = npu_busy_cycles;
  TfLiteStatus s = interp.Invoke();
#ifdef BENCH_FUSE
  if (fuser.Finish()) s = kTfLiteError;
#endif
  const uint32_t t1 = plat_cycles();
#ifndef __riscv
  if (const char* f = getenv("BENCH_OUT")) {  // PC build: raw outputs for a comparison with another runtime
    FILE* o = fopen(f, "wb");
    for (size_t i = 0; i < interp.outputs_size(); i++) fwrite(interp.output(i)->data.raw, 1, interp.output(i)->bytes, o);
    fclose(o);
  }
#endif
  for (size_t i = 0; i < interp.outputs_size(); i++)
    out("crc output %u: %08x (%u bytes)\n", unsigned(i), unsigned(crc32(interp.output(i)->data.raw, interp.output(i)->bytes)), unsigned(interp.output(i)->bytes));
  out("time infer %u npu %u\n", unsigned(t1 - t), unsigned(npu_busy_cycles - n));
  profiler.Print();
#ifdef BENCH_FUSE
  out("kept on the chip: %u operators in %u groups, %u on their own; %u queues sent again\n", unsigned(npu_fuse_stats.fused), unsigned(npu_fuse_stats.runs), unsigned(npu_fuse_stats.single), unsigned(npu_fuse_stats.replayed));
#endif
  out("done status %d\n", int(s));
}
