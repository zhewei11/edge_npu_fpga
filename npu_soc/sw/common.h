// SPDX-License-Identifier: Apache-2.0 -- console output, per-operator profiler, CRC for the applications
#pragma once
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "npu.h"
#include "platform.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"

namespace {
void out(const char* fmt, ...) {
  char buf[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  for (const char* p = buf; *p; p++) plat_putc(*p);
}

struct Profiler : tflite::MicroProfilerInterface {  // cycles per operator type
  struct Row { const char* tag; uint32_t n, total, npu, lists, cpu; } rows[24];
  int used = 0;
  uint32_t t0 = 0, npu0 = 0, lists0 = 0, cpu0 = 0;
  const uint32_t* on_cpu = nullptr;                    // npu::on_cpu, if these kernels are linked in
  void (*before)() = nullptr, (*after)() = nullptr;     // called around every operator
  uint32_t BeginEvent(const char* tag) override {
    int i = 0;
    while (i < used && strcmp(rows[i].tag, tag)) i++;
    if (i == 24) rows[--i].tag = "others";              // the last row for all that have none
    else if (i == used) rows[used++] = {tag, 0, 0, 0, 0, 0};
    npu0 = npu_busy_cycles, lists0 = npu_lists, cpu0 = on_cpu ? *on_cpu : 0;
    t0 = plat_cycles();
    if (before) before();
    return uint32_t(i);
  }
  void EndEvent(uint32_t h) override {
    if (after) after();
    rows[h].total += plat_cycles() - t0;
    rows[h].npu += npu_busy_cycles - npu0, rows[h].lists += npu_lists - lists0, rows[h].cpu += on_cpu ? *on_cpu - cpu0 : 0;
    rows[h].n++;
  }
  void Print() const {
    for (int i = 0; i < used; i++) {
      out("  %-18s x%-3u %10u cycles, NPU %u", rows[i].tag, unsigned(rows[i].n), unsigned(rows[i].total), unsigned(rows[i].npu));
      if (rows[i].lists) out(" in %u lists", unsigned(rows[i].lists));
      if (rows[i].cpu) out(", %u of them on the CPU", unsigned(rows[i].cpu));
      out("\n");
    }
  }
} profiler;

uint32_t crc32(const void* data, size_t n) {
  uint32_t c = ~0u;
  for (auto p = static_cast<const uint8_t*>(data); n--;) {
    c ^= *p++;
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1));
  }
  return ~c;
}
}  // namespace
