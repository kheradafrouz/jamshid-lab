# Model G — Gated Dual-Scale Convolution-Attention Hybrid

## 1. Research motivation and available evidence

The repository contains parameter counts for all seven earlier models and a
Persian audit report, but **no training curves, checkpoints, corpus or
tokenizer assets**. Therefore no claim of quality superiority can be derived
from data. The design of G is based on the architectural analysis below and
must be treated as an explicit, falsifiable hypothesis.

| Evidence available at design time | Consequence for G |
|---|---|
| Base and A–F all sit at 11.67–11.76M parameters (legacy `param_counts.json`). | G can use a smaller budget (~9.2M) and still be compared at equal steps/tokens; report this difference. |
| A, B, D, E use Mamba S6, Gated DeltaNet or RetNet. Their exact scans are Python time-step loops and have no fused GPU kernels in this repo (audit report, `modules/ssm.py`, `deltanet.py`, `retention.py`). | A model without recurrence can be trained and evaluated much faster per step on the available hardware at this small scale. |
| E is pure recurrence with no explicit local mechanism; C adds gated short convolution as a local-pattern fix; F fuses Mamba and convolution in parallel and pays both costs per block. | A parallel, local operator with multiple receptive fields can keep the locality benefit without recurrence cost. |
| The historical flash-attention micro-benchmark (RTX 3050, archived JSON) shows SDPA flash attention is ~1.09× faster than the automatic backend for one attention shape. | Attention layers are acceptable if they are a minority of layers; local convolution does most of the work. |

## 2. Hypothesis

1. **Limitation addressed:** step-by-step recurrent token mixing limits
   training speed on modest hardware, and pure recurrence loses accurate
   local copying.
2. **Responsible property:** exact sequential scans in Mamba, DeltaNet and
   RetNet; a single kernel size in C and F.
3. **Proposed modification:** each token-mixing layer is either
   - a **gated dual-scale causal depthwise convolution**: two parallel
     depthwise convolutions with kernel sizes 3 and 7, mixed per channel by a
     learned sigmoid gate, followed by an input SiLU gate and output
     projection, or
   - a **GQA attention layer** (8 query heads / 4 KV heads, RoPE, RMSNorm,
     SwiGLU) with either a 128-token sliding window (3 layers) or full causal
     context (1 final layer).
4. **Why it should help:** both convolutions are parallel across time (no
   Python time-step loop), the k=3 filter preserves sharp token-level
   patterns while k=7 extends the local receptive field, and the learned
   per-channel mix lets each feature choose its preferred scale. Four
   attention layers out of twelve provide explicit token interaction where
   convolution alone cannot reach beyond 7 tokens.
5. **Expected trade-offs:** any dependency beyond the local window must pass
   through attention, so long-range retrieval/copying should be weaker than a
   recurrent model at the same token budget. G has ~9.2M parameters versus
   ~11.7M for the others, which is also a disadvantage at equal steps.
6. **Disproving result:** G fails to reach comparable validation loss to C/F
   at the same optimizer steps and tokens on the same data, or removing the
   per-channel mix gate changes nothing.

## 3. Architecture and mathematical structure

Per layer schedule (12 layers, explicit in `configs/models/model_g.toml`):

```
0  conv             6  conv
1  conv             7  conv
2  sliding_attention 8  sliding_attention
3  conv             9  conv
4  conv             10 conv
5  sliding_attention 11 full_attention (global)
```

Composition: 8 dual-scale convolution blocks, 3 sliding-window GQA blocks,
1 global GQA block.

```mermaid
flowchart TD
    X[Input ids] --> E[Token embedding + dropout]
    E --> C1[Dual-scale gated conv block]
    C1 --> C2[Dual-scale gated conv block]
    C2 --> S1[Sliding-window GQA block, window 128]
    S1 --> C3 --> C4 --> S2[Sliding-window GQA]
    S2 --> C5 --> C6 --> S3[Sliding-window GQA]
    S3 --> C7 --> C8 --> G[Global GQA block]
    G --> N[RMSNorm] --> H[LM head tied] --> O[Logits]
```

Dual-scale convolution core:

\[
h_3 = \text{DWConv}_{k=3}(x), \quad h_7 = \text{DWConv}_{k=7}(x), \quad
m = \sigma(W_m x)
\]
\[
y = m \odot h_3 + (1-m) \odot h_7, \quad
\text{out} = W_o\bigl(y \odot \text{SiLU}(W_i x)\bigr)
\]

Both convolutions are causal (left-only padding of `k-1`), verified by tests.
Attention blocks use pre-norm residual layers with RoPE, causal masking,
sliding-window mask for the three local layers, and no window for the final
global layer.

## 4. Configuration and parameter count

`configs/models/model_g.toml`: vocab 8192, context 512, d_model 256,
n_layer 12, n_head 8, n_kv_head 4, ffn_hidden 512 (SwiGLU), conv_kernel 7,
sliding_window 128, dropout 0.1, tied embeddings, `max_parameters = 12,000,000`.

Exact total = trainable = **9,201,920** parameters:

| Component | Parameters |
|---|---:|
| Tied token embedding | 2,097,152 |
| Dual-scale convolution cores | 1,593,344 |
| Feed-forward (SwiGLU) | 4,718,592 |
| Attention (4 GQA layers) | 786,432 |
| Normalization | 6,144 |
| Other (gates/biases) | 256 |

## 5. Expected strengths and weaknesses

- **Strengths:** no sequential time-step Python loop; most layers linear in
  sequence length; locally precise with two receptive fields; fewer
  parameters than baseline leaves budget headroom.
- **Weaknesses:** long-range information crosses at most 4 attention layers;
  lower capacity (~9.2M vs ~11.7M); no recurrent state for unbounded memory.
- **Memory:** sliding-window attention layers store an O(T·window) mask and
  SDPA buffers; global layer is O(T²) for T ≤ 512. Parameters need ~37 MB in
  fp32 weights (excluding activations).
- **Training behavior (expected, not measured):** stable and faster than
  recurrent models per step; validation quality is an open question.

## 6. Current limitations

No full-corpus experiment has been run for G because the corpus and
tokenizer are not part of the repository. The CPU benchmark results in
`results/benchmarks/` measure speed, memory and parameter counts only, on
real constructed models with synthetic inputs. They support the speed
hypothesis on this hardware but do not measure language quality.
