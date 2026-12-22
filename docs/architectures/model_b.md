# Model B — Gated DeltaNet-GQA-Mamba Hybrid

**Config:** `configs/models/model_b.toml` · **Architecture id:**
`deltanet_gqa_mamba` (alias: `model_b`) · **Total parameters:** 11,690,800 ·
**vs Base:** −0.13%

## Purpose

Explores a delta-rule linear attention mixer combined with Mamba and a small
number of softmax GQA layers.

## Architecture

- 12 RMSNorm blocks: **6 Gated DeltaNet layers + 4 GQA layers + 2 Mamba
  layers**. GQA layers are `[3, 7, 9, 11]`, Mamba layers are `[6, 10]`, and
  the remaining layers are Gated DeltaNet.
- GQA: 8 query heads / 4 KV heads with RoPE.
- SwiGLU FFN (`ffn_hidden = 768`), tied embeddings, dropout 0.1.
- Gated DeltaNet: 4 heads, `head_dim = 64`; exact recurrence with decay/update
  gates. Mamba: `d_state = 32`, `d_conv = 4`, `dt_rank = 16`, `expand = 2`.

## Implementation notes

Exact Python recurrence loops are used. Correctness, causality and
incremental-vs-full agreement are covered by the architecture/causality tests.
Performance is CPU-bound by the Python loop; see benchmark results.

## References

Yang et al. 2024 (Gated Delta Networks); Schlag et al. 2021 (Fast Weight
Programmers); Gu & Dao 2023 (Mamba).
