// SPDX-License-Identifier: Apache-2.0
// npu_rtl.h: the Verilated coprocessor with the DRAM model of the other tests (sim/cop_model.h), which also checks the AXI rules.
#include "npu_rtl.h"
#include "cop_model.h"
double sc_time_stamp() { return 0; }
namespace {
CopModel& m(void* p) { return *static_cast<CopModel*>(p); }
void* open(uint8_t* dram, uint64_t bytes, int latency) {
  Verilated::randReset(2), Verilated::randSeed(1);                        // registers and memories start with random contents
  CopModel* const c = new CopModel;
  return c->dram = dram, c->dram_size = bytes, c->latency = latency, c;
}
uint64_t run(void* p, uint64_t cycles) {
  CopModel& c = m(p);
  const uint64_t t0 = c.now;
  const int before = c.t.irq_o;
  while (c.now - t0 < cycles && c.t.irq_o == before) c.tick();
  return c.now - t0;
}
void write(void* p, uint32_t reg, uint32_t value) {
  if (reg == COP_AXI) m(p).attr = int(value & 0x7f);                      // the model checks that transfers have the attributes the host asked for
  m(p).wr(reg, value);
}
const npu_rtl_api api = {
    open,
    [](void* p, void (*f)(uint64_t, uint32_t, int)) { m(p).touched = f; },
    [](void* p) { return m(p).now; },
    run,
    [](void* p, uint32_t reg) { return m(p).rd(reg); },
    write,
    [](void* p) { return int(m(p).t.irq_o); },
    [](void* p) { return int(!(m(p).rd(COP_STATUS) & 15) && m(p).quiet()); },
};
}  // namespace
extern "C" const npu_rtl_api* npu_rtl(void) { return &api; }
