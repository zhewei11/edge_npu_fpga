// SPDX-License-Identifier: Apache-2.0
#include "npu_arena.h"

#include "npu.h"

namespace npu {
namespace {
constexpr int kSlack = 3072;       // what the interpreter allocates in the arena after the plan is made
constexpr int kMaxWork = 224 * 1024;
}  // namespace

ArenaPlanner::ArenaPlanner(uint8_t* arena, uint8_t* ext, uint32_t ext_bytes) : ext_(ext), ext_limit_(int(ext_bytes)) {
  arena_ = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(arena) + 15) & ~uintptr_t(15));
}

TfLiteStatus ArenaPlanner::Init(unsigned char* scratch, int scratch_size) {
  buffers_ = reinterpret_cast<Buffer*>((reinterpret_cast<uintptr_t>(scratch) + 7) & ~uintptr_t(7));
  capacity_ = (scratch_size - 8) / int(sizeof(Buffer));
  limit_ = (int(scratch + scratch_size - arena_) - kSlack) & ~15;
  count_ = 0, planned_ = false;
  return kTfLiteOk;
}

TfLiteStatus ArenaPlanner::AddBuffer(int size, int first, int last) {
  if (count_ >= capacity_) return kTfLiteError;
  buffers_[count_++] = {(size + 15) & ~15, first, last, 0, false, false};
  planned_ = false;
  return kTfLiteOk;
}

// Lowest offset below `limit` at which b does not collide with a buffer that is in use at the same time; -1: none.
int ArenaPlanner::Place(const Buffer& b, bool ext, int limit) const {
  int at = 0;
  for (bool moved = true; moved;) {
    moved = false;
    if (at + b.size > limit) return -1;
    for (int i = 0; i < count_; i++) {
      const Buffer& o = buffers_[i];
      if (o.placed && o.ext == ext && o.first <= b.last && b.first <= o.last && at < o.offset + o.size && o.offset < at + b.size)
        at = o.offset + o.size, moved = true;
    }
  }
  return at;
}

// Short-lived buffers first: they need the least space for the traffic they save. Then the large ones.
// The work area is kept free from step `from` to step `to`.
bool ArenaPlanner::PlaceAll(int from, int to) {
  bool all = true;
  used_ = ext_used_ = 0;
  for (int i = 0; i < count_; i++) buffers_[i].placed = false;
  for (int n = 0; n < count_; n++) {
    Buffer* b = nullptr;
    for (int i = 0; i < count_; i++) {
      Buffer& c = buffers_[i];
      if (c.placed) continue;
      const int d = b ? (c.last - c.first) - (b->last - b->first) : -1;
      if (d < 0 || (d == 0 && c.size > b->size)) b = &c;
    }
    const bool busy = b->first <= to && from <= b->last;
    int at = Place(*b, false, busy ? limit_ - work_ : limit_);
    b->ext = at < 0;
    if (b->ext) {
      all = false;
      at = Place(*b, true, ext_limit_);
      if (at < 0) return used_ = -1, false;
    }
    int& top = b->ext ? ext_used_ : used_;
    if (at + b->size > top) top = at + b->size;
    b->offset = at, b->placed = true;
  }
  return all;
}

TfLiteStatus ArenaPlanner::Plan() {
  planned_ = true, work_ = spare_ = 0;
  if (PlaceAll(1, 0)) {            // everything fits: what is left helps kernels that rearrange their input
    spare_ = limit_ - used_;
    if (spare_ < NPU_STAGE_BYTES) return spare_ = 0, npu_set_work(nullptr, 0), kTfLiteOk;      // they have the staging area
    npu_set_work(arena_ + used_, uint32_t(spare_));
    used_ = limit_;                // so that the allocator notices if it runs into the work area later
    return kTfLiteOk;
  }
  work_ = limit_ / 5 * 2 & ~15;
  if (work_ > kMaxWork) work_ = kMaxWork;
  int from = 1 << 30, to = -1;
  for (;;) {                       // until every external buffer lives inside the period with a work area
    int a = from, b = to;
    PlaceAll(from, to);
    if (used_ < 0) return kTfLiteError;
    for (int i = 0; i < count_; i++) {
      if (!buffers_[i].ext) continue;
      if (buffers_[i].first < a) a = buffers_[i].first;
      if (buffers_[i].last > b) b = buffers_[i].last;
    }
    if (a == from && b == to) break;
    from = a, to = b;
  }
  npu_set_work(arena_ + limit_ - work_, uint32_t(work_));
  used_ = limit_;
  return kTfLiteOk;
}

TfLiteStatus ArenaPlanner::GetOffsetForBuffer(int index, int* offset) {
  if (!planned_ && Plan() != kTfLiteOk) return kTfLiteError;
  const Buffer& b = buffers_[index];
  *offset = b.ext ? int(ext_ + b.offset - arena_) : b.offset;
  return kTfLiteOk;
}
}  // namespace npu
