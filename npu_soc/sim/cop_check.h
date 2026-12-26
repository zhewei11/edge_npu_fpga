// SPDX-License-Identifier: Apache-2.0
// Finds races in a command list without running it: two accesses to the same bytes of a local buffer, at least one of them a write,
// that no WAIT, register write or queue orders. Simulation alone would only show such a race if the timing happened to be bad.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct CopCheck {
  struct Range { int64_t lo, hi; const char* what; };           // [lo, hi)
  struct Job { std::vector<Range> early, late, out; };          // weights and parameters: read before the job starts; input; output
  struct Core { uint32_t reg[32] = {}, last[32] = {}; bool any = false; std::vector<Job> jobs; };     // jobs[0] may be running, the others wait
  int cores = 1;
  int64_t bytes = 0;
  std::vector<Core> core;
  std::vector<Range> loads[8], stores[8];                       // possibly still in progress, per engine
  size_t at = 0;                                                // command word, for the message
  uint64_t jobs = 0, checks = 0;
  struct Block { int64_t at, len, rows, step; };                // in DRAM
  std::vector<Block> xloads, xstores;
  static bool meet(const Block& a, const Block& b) {            // row by row where a row is shorter than its step
    const auto lo = [](const Block& x) { return std::min(x.at, x.at + (x.rows - 1) * x.step); };
    const auto hi = [](const Block& x) { return std::max(x.at, x.at + (x.rows - 1) * x.step) + x.len; };
    if (lo(a) >= hi(b) || lo(b) >= hi(a)) return false;
    if (a.rows > 1 && std::abs(a.step) > a.len) { for (int64_t i = 0; i < a.rows; i++) if (meet({a.at + i * a.step, a.len, 1, 0}, b)) return true; return false; }
    if (b.rows > 1 && std::abs(b.step) > b.len) return meet(b, a);
    return true;
  }

  void init(uint32_t config, uint32_t config2) { bytes = int64_t(config & 0xffff) * 1024, cores = int(config2 & 255), core.assign(size_t(cores), Core()); }
  [[noreturn]] void die(const char* why, const Range& a, const Range& b) {
    printf("RACE in the command list at word %zu: %s: %s [%llx, %llx) and %s [%llx, %llx)\n", at, why, a.what, (long long)a.lo, (long long)a.hi, b.what, (long long)b.lo, (long long)b.hi);
    fflush(stdout), exit(3);
  }
  void clash(const Range& a, const std::vector<Range>& b, const char* why) { for (const Range& r : b) { checks++; if (a.lo < r.hi && r.lo < a.hi) die(why, a, r); } }
  void inside(const Range& r) { if (r.lo < 0 || r.hi > bytes) die("outside the local buffer", r, r); }

  void slot(Core& c) {                                          // the last job has been taken: those before it are finished, its weights are in
    if (c.jobs.size() > 1) c.jobs.erase(c.jobs.begin(), c.jobs.end() - 1);
    if (!c.jobs.empty()) c.jobs[0].early.clear();
  }
  void start(int i) {
    Core& c = core[size_t(i)];
    const uint32_t* r = c.reg;
    const auto a20 = [](uint32_t v) { return int64_t(v & 0xfffff); };
    const int mode = r[1] & 7;
    const auto flag = [&](int b) { return (r[1] >> b & 1) != 0; };
    const int64_t ic = r[11] >> 16, oc = r[11] & 0xffff, kh = r[12] >> 24, kw = r[12] >> 16 & 255, k = kh * kw;
    const int64_t ih = r[9] >> 16, iw = r[9] & 0xffff, oh = r[10] >> 16, ow = r[10] & 0xffff, pt = r[13] >> 16, pl = r[13] & 0xffff, len = r[19];
    const int64_t sh = r[12] >> 8 & 255, sw = r[12] & 255, dh = r[28] >> 16, dw = r[28] & 0xffff;
    Job j;
    if (mode <= 2) {
      const bool raw = flag(16), ones = flag(17), share = flag(18), uni = flag(22), keep = flag(23);
      // offsets of the pixels that lie in the image; rows and columns are independent
      const auto span = [](int64_t n, int64_t k, int64_t s, int64_t d, int64_t pad, int64_t size, int64_t step, int64_t kstep, int64_t* lo, int64_t* hi) {
        *lo = INT64_MAX, *hi = INT64_MIN;
        for (int64_t o = 0; o < n; o++) for (int64_t q = 0; q < k; q++) {
          const int64_t at = o * s - pad + q * d, a = o * step + q * kstep;
          if (at >= 0 && at < size) *lo = std::min(*lo, a), *hi = std::max(*hi, a);
        }
        return *lo <= *hi;
      };
      int64_t y0, y1, x0, x1;
      if (span(oh, kh, sh, dh, pt, ih, a20(r[15]), a20(r[14]), &y0, &y1) && span(ow, kw, sw, dw, pl, iw, a20(r[16]), a20(r[29]), &x0, &x1)) {
        const int64_t first = (a20(r[2]) + y0 + x0) & 0xfffff;    // the padding may lie before address 0: 20-bit addresses wrap
        j.late.push_back({first, first + y1 - y0 + x1 - x0 + (mode ? oc : ic), "input"});
      }
      const int64_t w = a20(r[5]);
      if (mode < 2 && !keep) {
        if (!ones) j.early.push_back({w, w + (mode == 0 ? (oc - 1) * a20(r[18]) + k * ic : share ? k * 8 - 7 : (k - 1) * ic + oc), "weights"});
        if (!flag(3)) j.early.push_back({a20(r[6]), a20(r[6]) + 4 * oc, "bias"});
        if (!raw && !uni) j.early.push_back({a20(r[7]), a20(r[7]) + 4 * oc, "multipliers"}), j.early.push_back({a20(r[8]), a20(r[8]) + 4 * oc, "shifts"});
      }
      j.out.push_back({a20(r[4]), a20(r[4]) + (oh - 1) * a20(r[30]) + (ow - 1) * a20(r[17]) + oc * (raw ? 4 : 1), "output"});
      if (keep) for (int q : {5, 6, 7, 8, 11, 12, 18}) if (!c.any || r[q] != c.last[q] || (r[1] | 1u << 23) != (c.last[1] | 1u << 23)) { printf("keep: register %d differs from the job before\n", q); exit(3); }
    } else if (mode == 3) {
      j.late.push_back({a20(r[2]), a20(r[2]) + len, "operand"});
      if (!flag(19)) j.late.push_back({a20(r[3]), a20(r[3]) + (flag(27) ? std::min(len, a20(r[15])) : len), "operand"});
      if (flag(20) && !flag(23)) j.early.push_back({a20(r[5]), a20(r[5]) + 1024, "table"});
      j.out.push_back({a20(r[4]), a20(r[4]) + len, "result"});
      if (flag(23) && !flag(21)) for (int q : {5, 24, 25, 26, 27}) if (!c.any || r[q] != c.last[q] || (r[1] | 1u << 23) != (c.last[1] | 1u << 23)) { printf("keep: register %d differs from the job before\n", q); exit(3); }
    } else {
      if (!flag(4)) j.late.push_back({a20(r[2]), a20(r[2]) + (oh * ow - 1) * a20(r[16]) + len, "source"});
      j.out.push_back({a20(r[4]), a20(r[4]) + (oh * ow - 1) * a20(r[17]) + len, "copy"});
    }
    for (auto* v : {&j.early, &j.late, &j.out}) for (const Range& x : *v) inside(x), clash(x, loads[i], "a job and a load it does not wait for");
    for (const Range& x : j.out) clash(x, stores[i], "a job overwrites what is being stored");
    for (const Range& x : j.early) for (const Job& o : c.jobs) clash(x, o.out, "weights are loaded before the job that makes them ends");
    for (const Range& x : j.out) for (const Job& o : c.jobs) clash(x, o.early, "a job overwrites weights that are still to be loaded");
    c.jobs.push_back(j), jobs++, c.any = true;
    for (int q = 0; q < 32; q++) c.last[q] = r[q];
  }
  bool show = false;                                      // print the list
  void run(const uint64_t* list, uint32_t words) {
    for (at = 0; at < words; at++) {
      const uint64_t w = list[at];
      if (show && w >> 56 == 1) printf("    %5zu engines %02x reg %2d = %08x\n", at, int(w >> 40 & 255), int(w >> 32 & 31), uint32_t(w));
      if (show && (w >> 56 == 2 || w >> 56 == 3)) printf("    %5zu engines %02x %s DRAM %llx step %d local %05x len %d rows %d step %d\n", at, int(list[at + 2] >> 56), w >> 56 == 2 ? "LOAD " : "STORE", (long long)(w & 0xffffffffffffull), int32_t(uint32_t(list[at + 2])), int(list[at + 1] & 0xfffff), int(list[at + 1] >> 24 & 0xffffff), int(list[at + 1] >> 48), int(int32_t(uint32_t(list[at + 2] >> 32 & 0xffffff) << 8) >> 8));
      if (show && w >> 56 == 4) printf("    %5zu engines %02x WAIT %d\n", at, int(w >> 40 & 255), int(w & 31));
      const uint32_t all = (1u << cores) - 1, m = (w >> 40 & 255) ? uint32_t(w >> 40 & 255) : all;
      switch (w >> 56) {
        case 1:
          for (int i = 0; i < cores; i++) if (m >> i & 1) {
            slot(core[size_t(i)]);
            if (w >> 32 & 31) core[size_t(i)].reg[w >> 32 & 31] = uint32_t(w); else start(i);
          }
          break;
        case 2: case 3: {
          const bool load = w >> 56 == 2;
          const uint64_t b = list[at + 1], s = list[at + 2];
          const uint32_t to = s >> 56 ? uint32_t(s >> 56) : load ? all : 1;
          const int64_t rows = int64_t(b >> 48), len = b >> 24 & 0xffffff, step = int64_t(int32_t(uint32_t(s >> 32 & 0xffffff) << 8) >> 8), a = b & 0xfffff;
          at += 2;
          if (!rows || !len) break;
          const int64_t end = a + (rows - 1) * step;
          const Range r = {a < end ? a : end, (a < end ? end : a) + len, load ? "load" : "store"};
          inside(r);
          const Block x = {int64_t(list[at - 2] & 0xffffffffffffull), len, rows, int64_t(int32_t(uint32_t(s)))};
          for (const Block& o : load ? xstores : xloads) if (checks++, meet(x, o)) {
            printf("RACE in the command list at word %zu: a %s in DRAM of what may still be %s\n", at, load ? "load" : "store", load ? "stored" : "loaded"), fflush(stdout), exit(3);
          }
          (load ? xloads : xstores).push_back(x);
          for (int i = 0; i < cores; i++) if (to >> i & 1) {
            for (const Job& j : core[size_t(i)].jobs) {
              clash(r, j.out, load ? "a load into the output of a job that may be running" : "a store of what a job may still be computing");
              if (load) clash(r, j.early, "a load overwrites weights that are still to be loaded"), clash(r, j.late, "a load overwrites the input of a job that may be running");
            }
            if (load) clash(r, stores[i], "a load overwrites what is being stored"), loads[i].push_back(r);
            else clash(r, loads[i], "a store of what is being loaded"), last_store = i, stores[i].push_back(r);
          }
          break;
        }
        case 4:
          for (int i = 0; i < cores; i++) if (m >> i & 1) { if (w & 1) core[size_t(i)].jobs.clear(); if (w & 8) slot(core[size_t(i)]); }
          if (w & 2) xloads.clear();
          if (w & 4) xstores.clear(); else if (w & 16 && !xstores.empty()) xstores.erase(xstores.begin(), xstores.end() - 1);
          for (int i = 0; i < 8; i++) {
            if (w & 2) loads[i].clear();
            if (w & 4) stores[i].clear();
            else if (w & 16 && !stores[i].empty()) { if (i == last_store) stores[i].erase(stores[i].begin(), stores[i].end() - 1); else stores[i].clear(); }
          }
          break;
        case 6:
          for (auto& c : core) c.jobs.clear();
          for (auto& v : loads) v.clear();
          for (auto& v : stores) v.clear();
          xloads.clear(), xstores.clear();
          return;
        default: break;
      }
    }
  }
  int last_store = 0;
};
