// SPDX-License-Identifier: Apache-2.0
// bench.cc on the PC with the simulated coprocessor: TFLite Micro and the kernels run natively as the host CPU would run them,
// every NPU operator runs on the RTL. Only the NPU's time is measured; the host's own work takes no simulated time.
// With -DNPU_DMA_SECTION (run_cop.sh) the NPU reaches only the arena, the model and the section npu_dma.
//   COP_LATENCY= cycles from a read request to its first word (default 40)
#define COP_HOOKS
#include "cop_model.h"
#include "platform.h"
extern "C" {
const uint32_t plat_clock_hz = 1;
void plat_init(void) {}
void plat_putc(char c) { putchar(c); }
int plat_getc(void) { return -1; }
uint32_t plat_cycles(void) { return 0; }
static uint8_t heap[64 << 20] __attribute__((aligned(16)));
uint8_t *plat_heap(uint32_t *bytes) { *bytes = sizeof heap; return heap; }
uint8_t *plat_dram(uint32_t *bytes) { *bytes = 0; return 0; }
uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] NPU_DMA __attribute__((aligned(64)));
void app_main(void);
}
double sc_time_stamp() { return 0; }
int main() {
  cop_open(false, 1);
  cop_core = getenv("COP_CORE") != nullptr;            // per-operator lines: cycles of the engines, without waiting for DRAM
  if (const char *l = getenv("COP_LATENCY")) cop->latency = atoi(l);
#ifdef NPU_DMA_SECTION
  cop_allow(heap, sizeof heap), cop_allow(model_data, size_t(model_data_end - model_data));
#endif
  if (!cop_ready()) return printf("the driver does not accept this NPU\n"), 1;
  app_main();
#ifdef NPU_DMA_SECTION
  if (cop_refused) return printf("%llu addresses out of the NPU's reach\n", (unsigned long long)cop_refused), 1;
#endif
  printf("cop: %llu cycles, core busy %llu, read %llu KB, written %llu KB, %llu lists, longest %llu cycles\n", (unsigned long long)cop->cycles, (unsigned long long)cop->core,
         (unsigned long long)cop->beats_r * CopModel::BUS / 1024, (unsigned long long)cop->beats_w * CopModel::BUS / 1024, (unsigned long long)cop->lists, (unsigned long long)cop->longest);
  return 0;
}
