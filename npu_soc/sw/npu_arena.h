// SPDX-License-Identifier: Apache-2.0
// Where TFLite Micro puts the tensors of a model: on the chip if they fit, the others in external memory.
#pragma once
#include "tensorflow/lite/micro/memory_planner/micro_memory_planner.h"

namespace npu {
// Memory planner for a MicroAllocator whose arena is on-chip. While any tensor in external memory is alive, a part of
// the arena is kept free as the driver's work area (npu_set_work), which holds the parts the NPU is working on. If all
// tensors fit, whatever remains is the work area, for kernels that need scratch memory. ext_bytes may be 0.
class ArenaPlanner : public tflite::MicroMemoryPlanner {
 public:
  // arena: the one given to the MicroAllocator; ext: external memory, 16-byte aligned, up to 2 GB from the arena
  ArenaPlanner(uint8_t* arena, uint8_t* ext, uint32_t ext_bytes);
  TfLiteStatus Init(unsigned char* scratch, int scratch_size) override;
  TfLiteStatus AddBuffer(int size, int first_time_used, int last_time_used) override;
  size_t GetMaximumMemorySize() override { return size_t(used_); }
  int GetBufferCount() override { return count_; }
  TfLiteStatus GetOffsetForBuffer(int index, int* offset) override;
  bool preserves_all_tensors() const override { return false; }
  uint32_t ext_used() const { return uint32_t(ext_used_); }      // bytes of external memory needed
  uint32_t work_bytes() const { return uint32_t(work_); }        // 0: everything is on the chip
  uint32_t spare_bytes() const { return uint32_t(spare_); }      // then: part of the arena that the tensors do not need

 private:
  struct Buffer { int size, first, last, offset; bool placed, ext; };
  int Place(const Buffer& b, bool ext, int limit) const;
  bool PlaceAll(int from, int to);
  TfLiteStatus Plan();
  uint8_t *arena_, *ext_;
  Buffer* buffers_ = nullptr;
  int capacity_ = 0, count_ = 0, limit_ = 0, ext_limit_, used_ = 0, ext_used_ = 0, work_ = 0, spare_ = 0;
  bool planned_ = false;
};
}  // namespace npu
