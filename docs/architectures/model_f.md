# Architecture F — Dual-Path Gated Mamba (DPGM)

## Status

Architecture F is an experimental research configuration in this repository.
Its design rationale is documented here; this document is not evidence that it
outperforms the other architectures. Quality and speed claims require controlled
runs on the same tokenizer, corpus, context length, hardware and training budget.

## Layer composition

The supplied 12-layer configuration uses:

- **Six dual-path layers** at indices `0, 1, 2, 4, 5, 6`.
- **Three sliding-window GQA layers** at indices `3, 7, 11`.
- **Three plain Mamba layers** at indices `8, 9, 10`.

The configuration uses 8 query heads, 4 key/value heads, RoPE, a 128-token
sliding window, and a causal short-convolution kernel of width 8 in the
parallel path. These are configuration defaults, not hard-coded requirements;
`configs/architectures/dpgm_hybrid.toml` is the authoritative preset.

## Dual-path block

The dual-path block pre-normalizes the residual stream and computes both paths
from that same normalized input:

\[
 y_m = \operatorname{Mamba}(h), \qquad
 y_c = \operatorname{GatedConv}(h), \qquad
 g = \sigma(W_g h),
\]

\[
 y = (1-g)\odot y_m + g\odot y_c.
\]

The fused branch is added to the residual stream, followed by a pre-normalized
feed-forward residual branch. The gate is per token and per channel. One
residual dropout is applied after fusion, rather than independently inside
both paths.

## Motivation and intended trade-offs

The Mamba path supplies input-dependent recurrent state mixing; the gated
causal convolution path provides a separate local-pattern extractor. A learned
gate lets each feature select a mixture of those representations. Periodic
sliding-window GQA layers provide explicit bounded-range token interaction.

This is a hypothesis about useful inductive biases, not a measured result.
The dual-path layers perform both Mamba and convolution computation, so they
cost more than a single-path recurrent block. Sliding-window attention is still
an attention operation and its actual memory/runtime depend on the PyTorch
backend and mask implementation.

## Implementation and limitations

The implementation is in `src/jamshid_lab/models/experimental.py`. The Mamba
scan is an exact PyTorch recurrence with chunked activation checkpointing on
CUDA training, not a fused selective-scan kernel. The DeltaNet and recurrent
RetNet paths also use Python-level time-step loops in their current forms.
Consequently, this repository should be treated as a correctness-oriented
research prototype until CUDA profiling and fused-kernel work are completed.

Before drawing conclusions, run the same data split, tokenizer, effective
batch size, optimizer-step budget, precision policy and hardware for each
architecture. Record peak memory, tokens/second, validation loss/perplexity,
multiple random seeds and checkpoint provenance. The default CPU smoke tests
verify basic forward/backward behavior only; they do not establish model quality.
