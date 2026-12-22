# Model C — Local-Global Conv-Mamba-GQA Hybrid

**Config:** `configs/models/model_c.toml` · **Architecture id:**
`conv_mamba_gqa` (alias: `model_c`) · **Total parameters:** 11,759,872 ·
**vs Base:** +0.46%

## Purpose

Adds an explicit local pattern operator (gated short convolution) before the
recurrent and attention mixers.

## Architecture

- 12 RMSNorm blocks: **4 gated short-conv layers + 4 Mamba layers + 4 GQA
  layers**. Conv layers are `[0, 1, 4, 5]`, Mamba `[2, 6, 8, 10]`, GQA
  `[3, 7, 9, 11]`.
- Gated short convolution uses kernel 8 with SiLU gating and a causal
  depthwise convolution.
- GQA: 8 query heads / 4 KV heads, RoPE.
- SwiGLU FFN (`ffn_hidden = 1024`), tied embeddings, dropout 0.1.
- Mamba: `d_state = 64`, `d_conv = 4`, `dt_rank = 16`, `expand = 2`.

## Observations

This model established the value of short convolution as a local-pattern fix
and informed the later designs F, G and H. Its conv layers are fully
parallel across time; the Mamba layers still use exact loops.
