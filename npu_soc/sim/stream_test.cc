// SPDX-License-Identifier: Apache-2.0
// stream_test net.stream input.bin reference.bin frames [clock_MHz row_rate_Hz]
// Feeds a recording hop by hop to sw/stream.c on the simulated coprocessor and compares every output byte with the .tflite model run over the
// whole recording by TFLite Micro's own kernels. Then: how long the slowest hop takes, compared with the time until the next one.
// Everything twice: with command lists planned in every hop, and with lists written beforehand (stream_record).  LISTS=0: only the first
//   HOPS= only the first ones, unless the model has a single output at the end (the rings of a network with dilation d go round after (k - 1) d / frames hops)
//   COP_LATENCY= cycles from a read request to its first word (default 40)   COP_RANDOM=seed: random timing   STREAM_PIN=0: all constants from DRAM
//   FAULTS=percent: so many hops go wrong (DRAM error, timeout, dead): the hop has to report it, and be right when it is computed again after npu_recover()
#define COP_HOOKS
#include <sys/time.h>
#include <algorithm>
#include <chrono>
#include <string>
#include "cop_model.h"
#include "stream.h"
double sc_time_stamp() { return 0; }
extern "C" uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64];
uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] NPU_DMA __attribute__((aligned(64)));
static int8_t* aligned(size_t n) { void* p; return posix_memalign(&p, 64, n + 64) ? nullptr : static_cast<int8_t*>(p); }
static int8_t* load(const char* name, size_t* n) {
  FILE* f = fopen(name, "rb");
  if (!f) perror(name), exit(2);
  fseek(f, 0, SEEK_END), *n = size_t(ftell(f)), rewind(f);
  int8_t* p = aligned(*n);
  if (fread(p, 1, *n, f) != *n) exit(2);
  return fclose(f), p;
}
int main(int argc, char** argv) {
  if (argc < 5) return 2;
  size_t nf, ni, nr;
  int8_t *file = load(argv[1], &nf), *in = load(argv[2], &ni), *ref = load(argv[3], &nr);
  const int frames = atoi(argv[4]);
  const double mhz = argc > 5 ? atof(argv[5]) : 100, rows_per_s = argc > 6 ? atof(argv[6]) : 0;
  const char* rnd = getenv("COP_RANDOM");
  cop_open(rnd != nullptr, rnd ? unsigned(atoi(rnd)) : 1);
  if (const char* l = getenv("COP_LATENCY")) cop->latency = atoi(l);
  stream_t s;
  const uint32_t bytes = stream_bytes(file, frames);
  int8_t* const mem = aligned(bytes);
#ifdef NPU_DMA_SECTION
  cop_allow(file, nf), cop_allow(mem, bytes);
#endif
  if (!cop_ready()) return printf("the driver does not accept this NPU\n"), 1;
  if (stream_open(&s, file, frames, mem)) return printf("stream_open failed\n"), 1;
  if (const char* p = getenv("STREAM_PIN")) if (!atoi(p)) npu_pin(nullptr, 0), s.pinned = 0;
  uint32_t bi, bo;
  stream_in(&s, &bi), stream_out(&s, &bo);
  const size_t all = ni / bi, hops = getenv("HOPS") && !s.file->last ? std::min(all, size_t(atoi(getenv("HOPS")))) : all;    // one output at the end: nothing to compare before it
  if (ni % bi || (s.file->last ? bo % nr : nr != all * bo)) return printf("%zu bytes of input, %u per hop; %zu bytes of output, %u per hop\n", ni, bi, nr, bo), 1;
  const uint32_t percent = getenv("FAULTS") ? uint32_t(atoi(getenv("FAULTS"))) : 0;
  size_t failed = 0;
  for (int recorded = 0; recorded < (getenv("LISTS") && !atoi(getenv("LISTS")) ? 1 : 2); recorded++) {
  uint32_t used = 0;
  if (recorded) {
    const uint32_t room = 32 << 20;
    int8_t* const lists = aligned(room);
    memset(lists, 0x5a, room);
#ifdef NPU_DMA_SECTION
    cop_allow(lists, room);
#endif
    if (!(used = stream_record(&s, lists, room))) return printf("stream_record failed\n"), 1;
    int8_t* const small = aligned(used);                          // exactly enough, and one byte less
#ifdef NPU_DMA_SECTION
    cop_allow(small, used);
#endif
    if (stream_record(&s, small, used - 8) || s.lists) return printf("stream_record: too little memory was not refused\n"), 1;
    if (stream_record(&s, small, used) != used) return printf("stream_record: other lists the second time\n"), 1;
  }
  uint32_t worst = 0, best = ~0u;
  const uint64_t r0 = cop->beats_r, w0 = cop->beats_w, l0 = cop->lists, c0 = cop_words, b0 = cop->core;
  uint64_t sum = 0;
  size_t bad = 0;
  std::mt19937 rng(7);
  uint32_t since = npu_busy_cycles, last_hop = 20000;
  for (size_t h = 0; h < hops; h++) {
    memcpy(stream_in(&s, nullptr), in + h * bi, bi);
    if (rng() % 100 < percent) cop_fault.in = 0, cop_fault.kind = int(rng() % FAULTS), cop_fault.after = rng() % (cop_fault.kind == FAULT_DRAM ? 500 : last_hop);
    const uint64_t hits = cop_fault.hits;
    int rc = stream_run(&s);
    if ((rc != 0) != (cop_fault.hits != hits) || (rc != 0) != (npu_error() != 0)) return printf("hop %zu: result %d after %d faults\n", h, rc, int(cop_fault.hits - hits)), 1;
    if (rc && npu_recover()) return printf("hop %zu: npu_recover() failed\n", h), 1;
    const uint32_t t = rc ? npu_busy_cycles : since;
    if (rc) rc = stream_run(&s);
    if (rc) return printf("hop %zu failed\n", h), 1;
    cop_fault.in = -1, last_hop = npu_busy_cycles - t, since = npu_busy_cycles;
    cop_record_mark();
    const uint32_t c = npu_busy_cycles - t;
    worst = std::max(worst, c), best = std::min(best, c), sum += c;
    const int8_t* o = stream_out(&s, nullptr);
    if (!s.file->last) for (uint32_t i = 0; i < bo; i++) bad += o[i] != ref[h * bo + i];
    else if (h + 1 == all) for (size_t i = 0; i < nr; i++) bad += o[bo - nr + i] != ref[i];
  }
  const double n = double(hops), in_rows = double(bi) / s.tensor[s.file->in].ch;
  const uint64_t beats = cop->beats_r - r0 + cop->beats_w - w0, busy = cop->core - b0, lists = cop->lists - l0, words = cop_words - c0;
  cop_null = true;                                                // the host's part: writing the lists, on this computer
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 2000; i++) stream_run(&s);
  const double host = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000;
  if (recorded) printf("  with lists for %u hops written beforehand, %u KB: %s; cycles %u..%u mean %.0f; host %.1f us", s.phases, used >> 10, bad ? "MISMATCH" : "bit-exact", best, worst, double(sum) / n, host);
  else printf("%d frames per hop (%.0f rows): %s, %zu hops; cycles %u..%u mean %.0f, engines busy %.0f, DRAM %.1f KB, %.0f command words in %.1f lists; pinned %u of %u bytes; buffers %u bytes; host %.1f us",
         frames, in_rows, bad ? "MISMATCH" : "bit-exact", hops, best, worst, double(sum) / n, double(busy) / n, double(beats) * CopModel::BUS / 1024 / n, double(words) / n, double(lists) / n, s.pinned, s.file->consts, bytes, host);
  if (rows_per_s > 0 && !recorded) printf("; at %.0f MHz %.3f ms every %.3f ms = %.1f%%", mhz, worst / mhz / 1e3, in_rows / rows_per_s * 1e3, worst / mhz / 1e6 / (in_rows / rows_per_s) * 100);
  printf("\n");
  if (bad) printf("%zu bytes differ\n", bad);
  if (percent) printf("  %llu hops reported an error and were computed again\n", (unsigned long long)cop_fault.hits);
  failed += bad;
  cop_null = false, stream_reset(&s);
  }
#ifdef NPU_DMA_SECTION
  if (cop_refused) return printf("%llu addresses out of the NPU's reach\n", (unsigned long long)cop_refused), 1;
#endif
  return failed != 0;
}
