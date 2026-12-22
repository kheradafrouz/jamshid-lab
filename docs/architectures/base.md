# Model Base — GPT-2 Baseline

**Config:** `configs/models/base.toml` · **Architecture id:** `baseline`
(aliases: `gpt2`, `base`) · **Model id:** `base` · **Total parameters:** 11,705,856

## Purpose

The control model for every comparison. It is the original GPT-2 style
decoder-only transformer ported into the new package with identical parameter
names, so legacy checkpoints remain loadable.

## Architecture

- 12 pre-LayerNorm transformer blocks (`d_model = 256`, `n_head = 8`,
  `head_dim = 32`).
- Learned absolute position embeddings (`context_length = 512`).
- Causal multi-head self-attention with softmax.
- GELU MLP (`ffn_hidden = 1024`).
- Token embedding `8192 × 256`, tied with the LM head.
- Dropout 0.1, LayerNorm epsilon 1e-5.

Total parameters: **11,705,856** (≤ 12,000,000 budget).

## Config notes

All values live in `configs/models/base.toml`. Create a variant by copying the
file and changing `id` and `[model]` fields; no Python change is needed.

## Limitations

Learned absolute positions and full attention over the context make it the
slowest baseline at long sequence lengths compared with GQA/local hybrids.
