// SPDX-License-Identifier: Apache-2.0
// Full-system simulation of the LiteX SoC (npu_soc.v): decodes the UART, optionally sends frames.
//   Vnpu_soc [-b cycles_per_bit] [-m max_Mcycles] [frame.rgb | bytes.raw ...]     (run in the directory with tcm0..7.hex)
// frame.rgb is sent as an image command, a .raw file byte for byte.
// -m defaults to 60 M cycles.
// Exits after the built-in frame plus every frame given on the command line.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "Vnpu_soc.h"
#include "verilated.h"
#ifdef PCTRACE   // sampling profiler: VFLAGS="-CFLAGS -DPCTRACE $PWD/npu_soc/sim/pctrace.vlt" build_soc.sh, then addr2line the pc.txt samples
#include "Vnpu_soc___024root.h"
#include "Vnpu_soc_npu_soc.h"
#include "Vnpu_soc_VexRiscv.h"
#endif

int main(int argc, char **argv) {
  int bit = 8, a = 1; double maxc = 60e6;
  for (; a + 1 < argc && argv[a][0] == '-'; a += 2) { if (argv[a][1] == 'b') bit = atoi(argv[a + 1]); else maxc = atof(argv[a + 1]) * 1e6; }
  std::vector<std::string> frames(argv + a, argv + argc), tx;
  auto *t = new Vnpu_soc;
  t->serial_rx = 1; t->rst = 1;
  uint64_t cyc = 0;
  int rxs = -1, rxd = 0, rxn = 0; std::string line; size_t sent = 0; int done = 0;           // UART from SoC
  std::string out; size_t op = 0; int ob = -1, ot = 0;                               // UART to SoC
  const int need = 1 + int(frames.size());
  auto w0 = std::chrono::steady_clock::now();
  while (done < need && double(cyc) < maxc) {
    t->clk = 0; t->eval(); t->clk = 1; t->eval();
    if (++cyc == 20) t->rst = 0;
    if (cyc < 40) continue;
#ifdef PCTRACE
    static FILE *pcf = fopen("pc.txt", "w");
    if (cyc % 997 == 0) fprintf(pcf, "%llu %08x\n", (unsigned long long)cyc, t->rootp->npu_soc->VexRiscv->memory_to_writeBack_PC);
#endif
    if (rxs < 0) {                                                                    // idle: look for a start bit
      if (!t->serial_tx) { rxs = bit + bit / 2; rxn = 0; rxd = 0; }
    } else if (--rxs == 0) {                                                          // middle of a data or stop bit
      if (rxn < 8) { rxd |= t->serial_tx << rxn++; rxs = bit; }
      else {
        rxs = -1;
        const char c = char(rxd);
        if (c == '\n') {
          printf("%s\n", line.c_str()); fflush(stdout);
          if (line.rfind("done", 0) == 0) {
            done++;
            if (sent < frames.size()) {
              const std::string &name = frames[sent++];
              FILE *f = fopen(name.c_str(), "rb"); if (!f) { perror("frame"); return 2; }
              out = name.size() > 4 && name.substr(name.size() - 4) == ".raw" ? "" : "I"; char buf[4096]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, k);
              fclose(f); op = 0; ob = -1; ot = 0;
            }
          }
          if (line.rfind("TRAP", 0) == 0) return 3;
          line.clear();
        } else if (c != '\r') line += c;
      }
    }
    if (op < out.size() && --ot <= 0) {                                               // one bit time
      ot = bit;
      uint8_t c = uint8_t(out[op]);
      if (ob < 0) { t->serial_rx = 0; ob = 0; }
      else if (ob < 8) t->serial_rx = (c >> ob++) & 1;
      else { t->serial_rx = 1; ob = -1; op++; }
    }
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  fprintf(stderr, "[sim] %.1f M cycles in %.0f s (%.2f MHz)\n", cyc / 1e6, s, cyc / s / 1e6);
  if (done < need) { fprintf(stderr, "[sim] cycle limit reached, partial line: %s\n", line.c_str()); return 1; }
  return 0;
}
