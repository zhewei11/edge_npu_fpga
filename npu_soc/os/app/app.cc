// SPDX-License-Identifier: Apache-2.0
// The same application on Linux and on FreeRTOS: runs whole .tflite models and a hop-by-hop network with the NPU, checks every result and measures how long
// it takes. What to do is a text file in the package (run.py), one command per line:
//   model NAME FRAMES      frames with other inputs, then the reference input: the CRC of the outputs has to be the PC's
//   loop NAME HZ HOPS      a streaming network, one hop per period, in a task of the highest priority; every output byte is compared
//   lists 0|1              loop: the command lists of all hops are written beforehand (stream_record), default 1
//   timer HZ N             only the wake-ups
//   null N                 empty command lists: what the operating system costs per list
//   errors                 a transfer outside of the NPU's memory and a list that takes too long: the driver has to notice, and the next list has to work
//   load 0|1               other work at the same time
//   memory                 latency of caches and DRAM as software sees them
//   link .., serve ..      Linux and FreeRTOS at the same time: link_linux.cc, link_r5.cc
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <new>

#include "app.h"
#include "npu_cop.h"
#include "npu_fuser.h"
#include "npu_kernels.h"
#include "platform.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

extern "C" {
uint8_t npu_stage[NPU_STAGE_BYTES + 2048 + 64] NPU_DMA __attribute__((aligned(64)));
uint32_t plat_cycles(void) { return uint32_t(os_ns()); }        // the kernels' profiler
}
int failures;
void out(const char* f, ...) {
  char s[240];
  va_list ap;
  va_start(ap, f), vsnprintf(s, sizeof s, f, ap), va_end(ap);
  os_out(s);
}

// ---------------------------------------------------------------- package
namespace {
struct Entry { char name[56]; uint32_t at, bytes; };
struct Package { char magic[8]; uint32_t count, npu; Entry e[1]; };      // npu: which one FreeRTOS uses
const Package* pack;
}  // namespace
const uint8_t* find(const char* name, const char* suffix, uint32_t* bytes) {
  char full[80];
  snprintf(full, sizeof full, "%s%s", name, suffix);
  for (uint32_t i = 0; i < pack->count; i++) if (!strcmp(pack->e[i].name, full)) return *bytes = pack->e[i].bytes, reinterpret_cast<const uint8_t*>(pack) + pack->e[i].at;
  return *bytes = 0, nullptr;
}
static const uint8_t* npu_file(const char* name, const char* suffix, uint32_t* bytes) {        // where the NPU can read it
  const uint8_t* p = find(name, suffix, bytes);
  if (!p || os_package_reachable()) return p;
  void* q = os_npu_memory(*bytes);
  return q ? static_cast<const uint8_t*>(memcpy(q, p, *bytes)) : nullptr;
}

// ---------------------------------------------------------------- statistics
static int compare(const void* a, const void* b) { const uint32_t x = *static_cast<const uint32_t*>(a), y = *static_cast<const uint32_t*>(b); return x < y ? -1 : x > y; }
Us us(uint64_t ns) { Us u; return snprintf(u.s, sizeof u.s, "%u.%02u", unsigned(ns / 1000), unsigned(ns / 10 % 100)), u; }
void spread(const char* what, uint32_t* t, uint32_t n) {       // sorts t
  uint64_t sum = 0;
  for (uint32_t i = 0; i < n; i++) sum += t[i];
  qsort(t, n, sizeof *t, compare);
  out("%s: n %u, us: min %s, mean %s, median %s, 99%% %s, 99.9%% %s, max %s\n", what, unsigned(n), us(t[0]).s, us(sum / n).s, us(t[n / 2]).s, us(t[uint64_t(n) * 99 / 100]).s,
      us(t[uint64_t(n) * 999 / 1000]).s, us(t[n - 1]).s);
}
static uint32_t crc32(const void* data, size_t n) {
  uint32_t c = ~0u;
  for (auto p = static_cast<const uint8_t*>(data); n--;) {
    c ^= *p++;
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1));
  }
  return ~c;
}

// ---------------------------------------------------------------- whole models
namespace {
struct Around : tflite::MicroProfilerInterface {               // tells the fuser which operator runs, and measures the operators
  npu::Fuser* fuser = nullptr;
  struct Row { const char* tag; uint32_t n; uint64_t ns, run; } rows[24];
  int used = 0;
  uint64_t t0 = 0, r0 = 0;
  uint32_t BeginEvent(const char* tag) override {
    int i = 0;
    while (i < used && strcmp(rows[i].tag, tag)) i++;
    if (i == 24) i--;
    else if (i == used) rows[used++] = {tag, 0, 0, 0};
    t0 = os_ns(), r0 = os_run_ns;
    if (fuser) fuser->Before();
    return uint32_t(i);
  }
  void EndEvent(uint32_t i) override {
    if (fuser) fuser->After();
    rows[i].n++, rows[i].ns += os_ns() - t0, rows[i].run += os_run_ns - r0;
  }
} around;

using Ops = npu::Resolver<64>;
void add_operators(Ops& ops) {
#include MODEL_OPS                                             // written by model/gen_ops.py: the operators of all models in the package
}
}  // namespace

void run_model(const char* name, uint32_t frames, Frames* each) {
  uint32_t bytes, in_bytes, crc_bytes;
  const uint8_t *file = npu_file(name, ".tflite", &bytes), *input = find(name, ".in", &in_bytes), *crcs = find(name, ".crc", &crc_bytes);
  if (!file || !input || !crcs) return failures++, out("model %s: not in the package\n", name);
  const uint64_t t0 = os_ns();
  static Ops* ops;
  if (!ops) ops = new Ops, add_operators(*ops);
  // The arena may be as large as there is room; arena_used_bytes() says what firmware for one model would give it. (Too small ones cannot be tried here:
  // TFLite Micro reports most, but not all of them as errors.)
  uint64_t* const lists = static_cast<uint64_t*>(os_npu_memory(1 << 20));
  uint8_t* arena = nullptr;
  size_t arena_bytes = 128 << 20;
  while (lists && arena_bytes && !(arena = static_cast<uint8_t*>(os_npu_memory(arena_bytes)))) arena_bytes /= 2;
  auto* const interp = new tflite::MicroInterpreter(tflite::GetModel(file), *ops, arena, arena_bytes, nullptr, &around);
  if (!arena || interp->AllocateTensors() != kTfLiteOk) return failures++, delete interp, out("model %s: does not start\n", name);
  auto* const fuser = new npu::Fuser;
  around.fuser = fuser->Init(tflite::GetModel(file)) ? fuser : nullptr, around.used = 0;
  npu_replay(lists, (1 << 20) / 8);
  const uint64_t setup = os_ns() - t0;
  uint32_t* const t = static_cast<uint32_t*>(malloc(frames * sizeof(uint32_t)));
  uint64_t run = 0, npu = 0, first = 0, cache = 0;
  uint32_t n_lists = 0;
  bool ok = true;
  const uint32_t warm = frames > 4 ? 2 : frames - 1;           // the first two write the command lists
  for (uint32_t f = 0; f < frames && ok; f++) {
    const uint8_t* from = input;
    for (size_t i = 0; i < interp->inputs_size(); i++) {       // the last frame is the reference input, the others have the same numbers in other places
      const size_t n = interp->input(i)->bytes, cut = f + 1 < frames ? (n / 2 + 4 * f) % n & ~size_t(3) : 0;
      memcpy(interp->input(i)->data.raw, from + cut, n - cut), memcpy(interp->input(i)->data.raw + n - cut, from, cut), from += n;
    }
    if (f == warm) around.used = 0;
    if (f + 1 == frames) interp->Reset();                      // a network with a state (LSTM): the reference has seen only this frame
    if (each) each->before(f);
    const uint64_t t1 = os_ns(), r1 = os_run_ns, m1 = os_cache_ns;
    const uint32_t c1 = npu_busy_cycles, l1 = npu_lists;
    ok = interp->Invoke() == kTfLiteOk;
    if (fuser->Finish()) ok = false;
    const uint64_t t2 = os_ns();
    t[f] = uint32_t(t2 - t1);
    if (each && ok) each->after(f, interp->output(0)->data.uint8, uint32_t(interp->output(0)->bytes));
    if (!f) first = t2 - t1;
    if (f >= warm) run += os_run_ns - r1, npu += npu_busy_cycles - c1, n_lists += npu_lists - l1, cache += os_cache_ns - m1;
  }
  const uint32_t n = frames - warm;
  const char* want = reinterpret_cast<const char*>(crcs);
  for (size_t i = 0; ok && i < interp->outputs_size(); i++) {
    char s[12];
    snprintf(s, sizeof s, "%08x", unsigned(crc32(interp->output(i)->data.raw, interp->output(i)->bytes)));
    if (memcmp(want + 9 * i, s, 8)) ok = false, out("output %u: %s, expected %.8s\n", unsigned(i), s, want + 9 * i);
  }
  if (!ok) failures++;
  uint64_t all = 0;
  for (uint32_t f = warm; f < frames; f++) all += t[f];
  npu = npu * 1000 / os_npu_mhz;
  out("model %s: %s; us per frame: %s = NPU %s + caches %s + system %s + CPU %s; %u lists; arena %u KB; first frame %s, setup %s\n", name, ok ? "bit-exact" : "WRONG", us(all / n).s,
      us(npu / n).s, us(cache / n).s, us((run - npu - cache) / n).s, us((all - run) / n).s, unsigned(n_lists / n), unsigned(interp->arena_used_bytes() / 1024),
      us(first).s, us(setup).s);
  if (n > 1) spread(name, t + warm, n);
  for (int i = 0; i < around.used; i++) {
    const auto& r = around.rows[i];
    if ((r.ns - r.run) / n > all / n / 50) out("  CPU in %s: %s us\n", r.tag, us((r.ns - r.run) / n).s);
  }
  npu_replay(nullptr, 0), npu_sync();
  free(t), delete fuser, delete interp, around.fuser = nullptr;
}

// ---------------------------------------------------------------- hop by hop
static bool lists_ahead = true;
bool loop_open(Loop& l, const char* name) {
  uint32_t bytes, in_bytes, ref_bytes;
  const uint8_t* const file = npu_file(name, ".stream", &bytes);
  l.in = find(name, ".in", &in_bytes), l.ref = find(name, ".ref", &ref_bytes);
  if (!file || !l.in || !l.ref) return failures++, out("%s: not in the package\n", name), false;
  void* const memory = os_npu_memory(stream_bytes(file, 1));
  if (!memory || stream_open(&l.s, file, 1, memory)) return failures++, out("%s: does not run on this NPU\n", name), false;
  stream_in(&l.s, &l.bytes_in), stream_out(&l.s, &l.bytes_out), l.hops = in_bytes / l.bytes_in;
  if (lists_ahead) {
    const uint64_t t0 = os_ns();
    const size_t before = os_npu_memory_mark(0), room = 16 << 20;
    void* const lists = os_npu_memory(room);
    const uint32_t recorded = lists ? stream_record(&l.s, lists, room) : 0;
    os_npu_memory_mark(before + recorded);
    out("%s: %u KB of command lists for %u hops, written in %s us\n", name, unsigned(recorded / 1024), unsigned(l.s.phases), us(os_ns() - t0).s);
    if (!recorded) failures++;
  }
  loop_hop(l, 0), stream_reset(&l.s);                          // the first time is slower than any other: caches and pages are cold
  return true;
}
int loop_hop(Loop& l, uint32_t h) {
  memcpy(stream_in(&l.s, nullptr), l.in + h * l.bytes_in, l.bytes_in);
  return stream_run(&l.s);
}
bool loop_same(const Loop& l, uint32_t h) { return !memcmp(stream_out(&l.s, nullptr), l.ref + h * l.bytes_out, l.bytes_out); }

namespace {
struct Hops { Loop* l; uint32_t n, *took, *late, bad, errors; };
int timed_loop_hop(void* arg, uint32_t k, uint32_t late) {
  const uint64_t t = os_ns();
  Hops& r = *static_cast<Hops*>(arg);
  const uint32_t h = k % r.l->hops;
  if (loop_hop(*r.l, h)) r.errors++, npu_recover();
  else if (!loop_same(*r.l, h)) r.bad++;
  r.late[k] = late, r.took[k] = uint32_t(os_ns() - t);
  if (h + 1 == r.l->hops) stream_reset(&r.l->s);               // the recording begins again; a real loop never does this: run_loop() leaves the next hop out
  return k + 1 < r.n;
}
void run_loop(const char* name, uint32_t hz, uint32_t n) {
  Loop l;
  if (!loop_open(l, name)) return;
  uint32_t* const done = static_cast<uint32_t*>(malloc(4 * n));
  Hops r = {&l, n, static_cast<uint32_t*>(calloc(n, 4)), static_cast<uint32_t*>(calloc(n, 4)), 0, 0};
  const uint32_t period = 1000000000u / hz, c0 = npu_busy_cycles, l0 = npu_lists;
  const uint64_t r0 = os_run_ns, m0 = os_cache_ns;
  if (os_periodic(period, timed_loop_hop, &r)) return failures++, out("loop %s: no periodic task\n", name);
  uint32_t missed = 0, m = 0;
  uint64_t all = 0;
  for (uint32_t i = 0; i < n; i++) {
    all += r.took[i];
    if (i && i % l.hops == 0) continue;                        // may have waited for stream_reset()
    r.late[m] = r.late[i], r.took[m] = r.took[i], done[m] = r.late[m] + r.took[m], missed += done[m] > period, m++;
  }
  if (r.bad || r.errors) failures++;
  const uint64_t npu = uint64_t(npu_busy_cycles - c0) * 1000 / os_npu_mhz, cache = os_cache_ns - m0, run = os_run_ns - r0;
  out("loop %s at %u Hz: %s, %u of %u hops later than their period; us per hop: %s = NPU %s + caches %s + system %s + CPU %s; %u lists\n", name, unsigned(hz),
      r.bad || r.errors ? "WRONG" : "bit-exact", unsigned(missed), unsigned(m), us(all / n).s, us(npu / n).s, us(cache / n).s, us((run - npu - cache) / n).s, us((all - run) / n).s,
      unsigned((npu_lists - l0) / n));
  spread("  wake-up after the timer", r.late, m), spread("  hop, start to end", r.took, m), spread("  timer to result", done, m);
  npu_pin(nullptr, 0), free(r.late), free(r.took), free(done);
}
struct Wakeups { uint32_t n, *late; };
int wakeup(void* arg, uint32_t k, uint32_t late) {
  const Wakeups& w = *static_cast<Wakeups*>(arg);
  w.late[k] = late;
  return k + 1 < w.n;
}
void run_timer(uint32_t hz, uint32_t n) {
  Wakeups w = {n, static_cast<uint32_t*>(calloc(n, 4))};
  if (os_periodic(1000000000u / hz, wakeup, &w)) return failures++, out("timer: no periodic task\n");
  spread("timer wake-up", w.late, n), free(w.late);
}

// ---------------------------------------------------------------- the operating system's share
void run_null(uint32_t n) {
  uint64_t* const list = static_cast<uint64_t*>(os_npu_memory(64));
  uint32_t* const t = static_cast<uint32_t*>(malloc(4 * n));
  uint32_t cycles = 0, bad = 0;
  uint64_t npu = 0;
  list[0] = uint64_t(COP_END) << 56;
  for (uint32_t i = 0; i < n + 16; i++) {                      // the first ones fill the caches
    const uint64_t t0 = os_ns();
    bad += cop_run(list, 1, &cycles) != 0;
    if (i >= 16) t[i - 16] = uint32_t(os_ns() - t0), npu += cycles;
  }
  if (bad) failures++;
  out("empty list: %u errors, NPU %s us\n", unsigned(bad), us(npu * 1000 / os_npu_mhz / n).s);
  spread("  call to return", t, n), free(t);
}
void run_errors() {
  const uint32_t loads = 1000, len = 65536;                    // more than 40 ms
  uint64_t* const list = static_cast<uint64_t*>(os_npu_memory((3 * loads + 8) * 8));
  const void* const data = os_npu_memory(len);
  uint32_t region, cycles;
  uint64_t offset, took = 0;
  if (!list || !data || cop_map(data, &region, &offset)) return failures++, out("errors: no memory\n");
  const auto send = [&](uint32_t words) {
    list[words++] = uint64_t(COP_END) << 56, cop_clean(list, words * 8);
    const uint64_t t0 = os_ns();
    const int rc = cop_send(list, words, &cycles);
    return took = os_ns() - t0, rc;
  };
  list[0] = uint64_t(COP_STORE) << 56 | uint64_t(region) << 52 | 0xfffff000u, list[1] = 1ull << 48 | 64ull << 24, list[2] = 1ull << 56;
  bool ok = send(3) != 0;
  out("errors: a transfer outside of the NPU's memory: %s after %s us, next list: ", ok ? "refused" : "NOT NOTICED", us(took).s);
  out("%s\n", send(0) ? ok = false, "FAILED" : "right");
  for (uint32_t i = 0; i < loads; i++) list[3 * i] = uint64_t(COP_LOAD) << 56 | uint64_t(region) << 52 | offset, list[3 * i + 1] = 1ull << 48 | uint64_t(len) << 24, list[3 * i + 2] = 0;
  const uint32_t before = os_npu_timeout_ms;
  os_npu_timeout_ms = 2;
  const bool stopped = send(3 * loads) != 0 && took < 25000000;
  os_npu_timeout_ms = before;
  out("errors: a list that takes too long, limit 2 ms: %s after %s us, next list: ", stopped ? "stopped" : "NOT STOPPED", us(took).s);
  out("%s\n", send(0) ? ok = false, "FAILED" : "right");
  if (!ok || !stopped) failures++;
}
void run_memory() {
  static uint8_t* m;
  const uint32_t most = 8 << 20;
  if (!m) m = static_cast<uint8_t*>(malloc(most + 64));
  if (!m) return out("memory: not enough\n");
  uint8_t* const p = reinterpret_cast<uint8_t*>((uintptr_t(m) + 63) & ~uintptr_t(63));
  for (uint32_t kb : {16u, 256u, 8192u}) {                     // a chain through all lines in a random order
    const uint32_t lines = kb * 16;
    uint32_t seed = 12345;
    uint32_t* const order = static_cast<uint32_t*>(malloc(4 * lines));
    if (!order) return;
    for (uint32_t i = 0; i < lines; i++) order[i] = i;
    for (uint32_t i = lines - 1; i; i--) { seed = seed * 1664525 + 1013904223; const uint32_t j = seed % (i + 1), x = order[i]; order[i] = order[j], order[j] = x; }
    for (uint32_t i = 0; i < lines; i++) *reinterpret_cast<void**>(p + 64ul * order[i]) = p + 64ul * order[(i + 1) % lines];
    free(order);
    void* q = p;
    const uint32_t steps = 65536;
    for (uint32_t i = 0; i < lines; i++) q = *static_cast<void* volatile*>(q);
    const uint64_t t0 = os_ns();
    for (uint32_t i = 0; i < steps; i++) q = *static_cast<void* volatile*>(q);
    const uint64_t t1 = os_ns();
    out("memory: %u KB, %s ns per load\n", unsigned(kb), us((t1 - t0) * 1000 / steps).s);
    if (!q) out("?\n");
  }
  const uint64_t t0 = os_ns();
  memcpy(p, p + (most >> 1), most >> 1);
  const uint64_t t1 = os_ns();
  out("memory: copies %u MB/s\n", unsigned(uint64_t(most >> 1) * 1000 / (t1 - t0)));
}
}  // namespace

extern "C" void app_run(void) {
  size_t bytes;
  pack = static_cast<const Package*>(os_package(&bytes));
  if (!pack || memcmp(pack->magic, "NPUPACK1", 8)) return out("no package\ndone, 1 failures\n");
  if (!cop_ready()) return out("no NPU, or the driver does not fit it\ndone, 1 failures\n");
  out("%s; NPU CONFIG %08x %08x, interface %u\n", os_name(), unsigned(cop_read(COP_CONFIG)), unsigned(cop_read(COP_CONFIG2)), unsigned(cop_read(COP_VERSION) >> 16));
  uint32_t n;
  const char* s = reinterpret_cast<const char*>(find("script", "", &n));
  for (const char* const end = s + n; s && s < end;) {
    char line[100], name[60] = "";
    unsigned a = 0, b = 0, k = 0;
    while (s < end && *s != '\n' && k < sizeof line - 1) line[k++] = *s++;
    line[k] = 0, s++;
    const size_t mark = os_npu_memory_mark(0);
    if (sscanf(line, "model %59s %u", name, &a) == 2) run_model(name, a);
    else if (sscanf(line, "loop %59s %u %u", name, &a, &b) == 3) run_loop(name, a, b);
    else if (sscanf(line, "timer %u %u", &a, &b) == 2) run_timer(a, b);
    else if (sscanf(line, "null %u", &a) == 1) run_null(a);
    else if (sscanf(line, "load %u", &a) == 1) os_load(int(a)), out("load %u\n", a);
    else if (sscanf(line, "lists %u", &a) == 1) lists_ahead = a;
    else if (!strcmp(line, "memory")) run_memory();
    else if (!strcmp(line, "errors")) run_errors();
#ifndef NO_LINK
    else if (link_command(line)) { }
#endif
    else if (k && line[0] != '#') failures++, out("? %s\n", line);
    os_npu_memory_mark(mark ? mark : ~size_t(0));
  }
  out("done, %d failures\n", failures);
}
