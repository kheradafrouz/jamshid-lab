# Model A — Mamba-GQA Hybrid

**Config:** `configs/models/model_a.toml` · **Architecture id:** `mamba_gqa`
(alias: `model_a`) · **Total parameters:** 11,698,432 · **vs Base:** −0.06%

## Purpose

First step away from pure attention: most layers use a linear-time state-space
mixer and every fourth layer supplies exact token interaction.

## Architecture

- 12 pre-RMSNorm blocks: **8 Mamba (S6) layers + 4 GQA layers** at indices
  `[2, 5, 8, 11]`.
- GQA: 8 query heads, 4 KV heads, RoPE (`theta = 10000`).
- SwiGLU FFN (`ffn_hidden = 1536`), RMSNorm epsilon 1e-6, dropout 0.1,
  tied embeddings.
- Mamba parameters: `d_state = 64`, `d_conv = 4`, `dt_rank = 16`,
  `expand = 2`.

## Implementation notes

The Mamba S6 scan is implemented as an exact Python time-step loop (no fused
CUDA kernel in this repository). It is numerically tested and causal, but
slower per token on CPU than parallel convolution (see measured results).

## References

Gu & Dao 2023 (Mamba); Ainslie et al. 2023 (GQA); Su et al. 2021 (RoPE).
