/* SPDX-License-Identifier: Apache-2.0
 * Llama-architecture inference on the NPU (model file: npu_soc/model/llm.py export).
 * Matrix products and attention run on npu_matvec / npu_wsum; the CPU does normalisation, rotary
 * embedding, softmax, SiLU and rescaling in fixed point. Weights may sit in SDRAM: they are streamed
 * through two on-chip buffers, the next block being fetched while the NPU works on the current one. */
#ifndef LLM_H_
#define LLM_H_
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t magic;
  int32_t bytes, dim, hidden, layers, heads, kv_heads, vocab, ctx, n_mats;
  int32_t mats, norms, rope, exp2, silu, piece_at, pieces, n_prompt, prompt;   /* byte offsets */
} llm_file_t;

typedef struct {
  const llm_file_t *f;
  int ctx;                       /* usable context length, limited by the memory for the KV cache */
  int kv_in_dram;
  uint32_t hash;                 /* over all logits of the last llm_step, for bit-exactness checks */
  uint32_t wait_cycles;          /* time spent waiting for SDRAM */
} llm_t;

/* fast: on-chip work memory. slow: SDRAM for the KV cache when it does not fit in fast (NULL: none).
 * Returns 0, or -1 when the model does not fit. */
int llm_init(llm_t *m, const void *file, uint8_t *fast, uint32_t fast_bytes, uint8_t *slow, uint32_t slow_bytes);
/* Feed one token at position pos. want: compute the logits and return the most likely next token. */
int llm_step(llm_t *m, int token, int pos, int want);
const char *llm_piece(const llm_t *m, int token, int *len);
#ifdef __cplusplus
}
#endif
#endif
