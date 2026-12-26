/* SPDX-License-Identifier: Apache-2.0
 * Text generation. The model is linked in (small ones) or sits at the start of SDRAM (LLM_IN_SDRAM).
 * Runs the prompt in the model file once, then takes commands on the UART (little endian):
 *   'P' n32 tokens32[n]   generate from a prompt      'L' bytes32 data   load a model file into SDRAM */
#include <stdarg.h>
#include <stdio.h>
#include "llm.h"
#include "npu.h"
#include "platform.h"

static void out(const char *fmt, ...) {
  char buf[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  for (const char *p = buf; *p; p++) plat_putc(*p);
}
static int get32(uint32_t *v) {
  *v = 0;
  for (int i = 0; i < 32; i += 8) {
    const int c = plat_getc();
    if (c < 0) return -1;
    *v |= (uint32_t)c << i;
  }
  return 0;
}

static llm_t m;
static int32_t seq[1024];

static int open_model(void) {
  uint32_t n, dn;
  uint8_t *fast = plat_heap(&n), *dram = plat_dram(&dn);
#ifdef LLM_IN_SDRAM
  const llm_file_t *f = (const llm_file_t *)(dram ? dram : model_data);
#else
  const llm_file_t *f = (const llm_file_t *)model_data;
#endif
  if (llm_init(&m, f, fast, n, dram ? dram + (32 << 20) : 0, dram ? dn - (32 << 20) : 0)) {
    out("no model, or it does not fit\n");
    return -1;
  }
  out("model %d bytes: dim %d, hidden %d, layers %d, heads %d/%d, vocab %d, context %d of %d\n", (int)f->bytes, (int)f->dim,
      (int)f->hidden, (int)f->layers, (int)f->heads, (int)f->kv_heads, (int)f->vocab, m.ctx, (int)f->ctx);
  return 0;
}

static void generate(int n, int steps) {   /* seq[0..n-1] = prompt */
  uint32_t hash = 0, t0 = plat_cycles(), t1 = t0, npu0 = npu_busy_cycles, npu1 = npu0, wait = 0;
  int pos = 0;
  const int prompt = n;
  if (steps > m.ctx) steps = m.ctx;
  out("text: ");
  for (; pos + 1 < steps; pos++) {
    const int want = pos + 1 >= n;
    const int tok = llm_step(&m, (int)seq[pos], pos, want);
    if (want) {
      hash = hash * 31 + m.hash;
      if (tok == 1 || tok == 2) break;     /* end of text */
      seq[n++] = tok;
    }
    int len;
    const char *s = llm_piece(&m, (int)seq[pos + 1], &len);
    if (pos == 0 && len && *s == ' ') s++, len--;
    while (len--) plat_putc(*s++);
    if (!want) t1 = plat_cycles(), npu1 = npu_busy_cycles;
    else wait += m.wait_cycles;
  }
  const uint32_t t2 = plat_cycles(), gen = (uint32_t)(n - prompt), per = gen ? (t2 - t1) / gen : 0;
  out("\ntokens: %d", prompt);
  for (int i = 0; i < n; i++) out(" %d", (int)seq[i]);
  out("\nhash %08x\n", (unsigned)hash);
  out("time prompt %u, per generated token %u cycles (NPU %u, waiting for SDRAM %u)", (unsigned)(t1 - t0), (unsigned)per,
      (unsigned)(gen ? (npu_busy_cycles - npu1) / gen : 0), (unsigned)(gen ? wait / gen : 0));
  if (per) out(", %u.%u tokens/s", (unsigned)(plat_clock_hz / per), (unsigned)(plat_clock_hz % per * 10ull / per));
  out("\ndone\n");
}

void app_main(void) {
  plat_init();
  int ok = !open_model();
  if (ok) {
    const int32_t *p = (const int32_t *)((const uint8_t *)m.f + m.f->prompt);
    for (int i = 0; i < m.f->n_prompt; i++) seq[i] = p[i];
    generate((int)m.f->n_prompt, STEPS);
  } else out("done\n");
  for (int c; (c = plat_getc()) >= 0;) {
    uint32_t n, v;
    if (c == 'P' && ok && !get32(&n) && n && n < (uint32_t)m.ctx) {
      for (uint32_t i = 0; i < n; i++) {
        if (get32(&v)) return;
        seq[i] = v < (uint32_t)m.f->vocab ? (int32_t)v : 0;
      }
      generate((int)n, m.ctx < STEPS ? m.ctx : STEPS);
    } else if (c == 'L' && !get32(&n)) {
      uint32_t size;
      volatile uint32_t *d = (volatile uint32_t *)plat_dram(&size);
      for (uint32_t i = 0; i < n; i += 4) {
        if (get32(&v)) return;
        if (d && i < size) d[i / 4] = v;
      }
      ok = !open_model();
      out("done\n");
    }
  }
}
