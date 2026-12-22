# Model D — RetNet-Mamba Hybrid

**Config:** `configs/models/model_d.toml` · **Architecture id:** `retnet_mamba`
(alias: `model_d`) · **Total parameters:** 11,708,160 · **vs Base:** +0.02%

## Purpose

Attention-free hybrid combining multi-scale retention with Mamba.

## Architecture

- 12 RMSNorm blocks: **6 RetNet retention layers + 6 Mamba (S6) layers**.
  Mamba layers are `[1, 3, 5, 7, 9, 11]`, the remaining layers use retention.
- Retention: 8 heads, `retnet_decay_base = 2.0` (geometric decay per head),
  recurrent state, with no softmax attention.
- SwiGLU FFN (`ffn_hidden = 1056`), tied embeddings, dropout 0.1.
- Mamba: `d_state = 32`, `d_conv = 4`, `dt_rank = 16`, `expand = 2`.

## Implementation notes

Retention and Mamba both use exact Python time-step recurrences. The model is
causal and covered by the shared tests; its CPU throughput is limited by the
sequential scan loops.
