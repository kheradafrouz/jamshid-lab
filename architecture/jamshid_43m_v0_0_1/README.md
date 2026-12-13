# Jamshid 43M v1 — Model Core

**Design baseline:** 13 December 2026  
**Scope:** five reusable PyTorch modules and their tests. This is not yet the
complete language model or a training system.

## Architecture contract

| Setting | Value |
|---|---:|
| Vocabulary (for full-model accounting) | 32,768 |
| Hidden size | 448 |
| Transformer blocks | 12 |
| Attention heads | 7 |
| Head dimension | 64 |
| SwiGLU intermediate size | 1,152 |
| Initial maximum context | 2,048 |
| RoPE base | 10,000 |
| Normalization | RMSNorm, epsilon 1e-6 |
| Attention | Causal MHA via PyTorch SDPA |
| MLP | SwiGLU |
| Bias | Disabled |
| Baseline dropout | 0 |

## Files

- `normalization.py`: FP32-internal RMSNorm; output preserves input dtype.
- `rope.py`: Split-Half RoPE; FP32 frequency/angle computation; supports
  shared `[S]` and per-example `[B,S]` position IDs. No cosine/sine cache in v1.
- `attention.py`: fused QKV projection, RoPE on Q/K only, causal SDPA.
- `mlp.py`: fused Gate/Up projection and SwiGLU.
- `block.py`: Pre-Norm attention and MLP residual paths.
- `tests/`: unit, reference, shape, causality, gradient, numerical-stability,
  mixed-precision, and parameter-count tests.

## Tensor conventions

- Block input/output: `[B, S, 448]`
- Q/K/V: `[B, 7, S, 64]`
- RoPE cosine/sine: `[1, 1, S, 64]` for shared positions, or
  `[B, 1, S, 64]` for per-example positions.
- MLP hidden activation: `[B, S, 1152]`

## Precision policy

Keep model parameters in FP32. Use `torch.autocast` around the model forward
pass for BF16/FP16 experiments. Do not globally call `.half()` or `.bfloat16()`
on the model under this policy. RMSNorm and RoPE perform their sensitive
arithmetic in FP32. Optimizer-state policy belongs to the training system.

## RoPE contract

Split-Half (NeoX-style) pairing is used:
`rotate_half(x) = concat(-x[..., D/2:], x[..., :D/2])`.

Valid positions are integers in `[0, 2047]`. A sequence of length 2048 is valid;
length 2049 and position ID 2048 are invalid. RoPE is computed once in the
future full-model forward and passed to every block.

## Attention and packed documents

Attention is causal only. There is no padding mask, KV cache, sliding window,
or cross-attention in this version. Input batches must contain valid full
sequences without padding. Baseline packed documents may attend to preceding
documents; document boundaries should be represented with EOS. Strict
document isolation would require a separate attention-mask design.

Next-token shifting belongs in exactly one place in the future data/model
pipeline. A common convention is `input_ids = tokens[:, :-1]` and
`labels = tokens[:, 1:]`; do not shift in both Dataset and Model.

## Initialization (future full-model responsibility)

Initialization is intentionally not performed in these component constructors.
The future full-model initializer owns it. Proposed baseline:

- Linear and token-embedding weights: Normal(0, 0.02)
- RMSNorm weights: ones
- No biases
- Residual output projections `o_proj` and `down_proj`: Normal with
  `std = 0.02 / sqrt(2 * num_layers)` (about 0.004082 for 12 layers)

If token embedding and LM head are tied, initialize their shared Parameter
only once.

## Parameter accounting

| Component | Parameters |
|---|---:|
| One attention module | 802,816 |
| One SwiGLU MLP | 1,548,288 |
| Two RMSNorms | 896 |
| One Transformer block | 2,352,000 |
| 12 blocks | 28,224,000 |
| Tied token embedding (`32768 × 448`) | 14,680,064 |
| Final RMSNorm | 448 |
| **Full-model estimate** | **42,904,512** |

The 42,904,512 total assumes a tied LM head. The LM head, token embedding,
final norm, full model, central initializer, tokenizer integration, generation,
optimizer, trainer, and checkpoint manager are not implemented here.

## Install / test

From the directory containing `jamshid_43m_v0_0_1/`:

```bash
python -m pip install torch pytest
python -m pytest -q jamshid_43m_v0_0_1/tests
```

The tests use small dimensions for fast CPU validation, except the explicit
2048-token numerical test and full architecture parameter-count tests. CUDA
and unsupported autocast combinations are skipped when unavailable.

## Local and Cloud

The same source modules are intended for local validation and cloud training.
Only runtime configuration (device, batch size, precision, data, checkpointing,
and training schedule) changes. Seed equality alone does not guarantee bitwise
identical initialization across different devices and software stacks; transfer
an actual initial checkpoint if exact identity is required.
