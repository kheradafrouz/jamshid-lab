# Model E — Pure Mamba

**Config:** `configs/models/model_e.toml` · **Architecture id:** `pure_mamba`
(alias: `model_e`) · **Total parameters:** 11,675,904 · **vs Base:** −0.26%

## Purpose

Ablation: remove attention entirely and use 12 Mamba (S6) layers.

## Architecture

- 12 Mamba (S6) blocks, no attention layers.
- Mamba SSM parameters: `d_state = 72`, `d_conv = 4`, `dt_rank = 24`,
  `expand = 3`; RMSNorm, tied embeddings, dropout 0.1.
- No separate FFN field is configured; the Mamba blocks carry the token
  mixing and channel mixing.

## Evidence and limitations

This model is the cleanest illustration of the cost of purely recurrent
mixing in this repository: all mixing is an exact Python scan loop, so it has
the lowest CPU throughput in the benchmark (about 247 tok/s at batch 2 × 32),
and it lacks an explicit local mechanism beyond the short conv inside Mamba.
Those two observations motivated Model G's parallel dual-scale convolution
design (stated as a hypothesis, not a measured quality claim).
