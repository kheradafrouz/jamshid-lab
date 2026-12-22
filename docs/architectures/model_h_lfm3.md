# Model H — LFM3 Text Backbone (parameter-constrained)

## 1. Scope

Model H implements the **text-only LFM3 backbone** from Liquid AI as a compact
autoregressive language model for this laboratory. It is a **faithful,
parameter-constrained implementation of the published LFM3 text-backbone
architecture**, not an exact reproduction of the LFM3-1.7B checkpoint and not
the multimodal LFM3 family (audio/video/image encoders and projectors are out
of scope).

References used as the technical specification:

- Liquid AI LFM3 announcement: <https://www.liquid.ai/blog/lfm3>
- Technical report: <https://arxiv.org/abs/2612.00514>
- Reference configuration: <https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/main/config.json>
- Reference implementation: <https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/main/modeling_lfm3.py>
- Transformers documentation: <https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/lfm3.md>

The repository is developed with limited Internet access; implementation
follows the architecture specification supplied with the task and the
published config values. Any detail that could not be checked against the
reference code is listed in section 7.

## 2. Published reference configuration (LFM3-1.7B-Base)

| Field | Reference value |
|---|---|
| `hidden_size` | 2048 |
| `intermediate_size` | 7680 |
| `num_hidden_layers` | 24 |
| `num_attention_heads` | 16 |
| `num_key_value_heads` | 4 |
| `head_dim` | 128 |
| `vocab_size` | 128000 |
| `sliding_window` | 256 |
| `conv_L_cache` | 7 |
| `conv_bias` | false |
| `norm_eps` | 1e-5 |
| `partial_rotary_factor` | 0.5 |
| `global_rope_theta` | 1000000 |
| `sliding_rope_theta` | 10000 |
| `use_sandwich_norm` | true |
| `tie_word_embeddings` | true |

Layer schedule (`conv` = gated short convolution, `sliding_attention`,
`full_attention` = global attention):

```
00 conv            08 sliding        16 sliding
01 conv            09 conv           17 conv
02 full_attention  10 full_attention 18 full_attention
03 conv            11 conv           19 conv
04 sliding         12 sliding        20 sliding
05 conv            13 conv           21 conv
06 full_attention  14 full_attention 22 full_attention
07 conv            15 conv           23 conv
```

Total: 13 convolution, 5 sliding-window attention, 6 global attention.

## 3. Implementation mapping

All operations live in `src/architectures/lfm3_h/model.py`:

| LFM3 component | Implementation | Notes |
|---|---|---|
| Gated short convolution (k=7) | `LFM3GatedShortConv` | `[B,C,X] = Linear(x)`; `G = B*X`; causal depthwise `Conv1d(k=7, groups=d, bias=false)`; `Y = C*V`; output `Linear(Y)`. Left-only padding `k-1`, output length preserved. Supports incremental conv state cache (`forward_cached`). |
| Sliding-window attention | `LFM3Attention(sliding_window=256)` | Causal GQA, additive causal+window mask, bounded KV cache of `window_size` tokens. |
| Global attention | `LFM3Attention(sliding_window=0)` | Full causal GQA over available history; unbounded KV cache. Distinct class path in `LFM3Block`; no local mask applied. |
| Head-wise gated attention | `LFM3Attention.gate_proj` | `gate = sigmoid(Linear(x))` with output dimension `n_head`; attention output per query head multiplied by its gate before `o_proj`. Applied to both sliding and global layers. |
| Query/key RMSNorm | `q_norm`, `k_norm` | RMSNorm over `head_dim` on Q and K head vectors. |
| Partial RoPE (global) | `rotary_dims = round(head_dim * 0.5) = 20`, theta 1e6 | First half (highest frequencies) rotated; remaining 20 dims pass through unchanged. |
| Full RoPE (sliding) | `rotary_dims = head_dim = 40`, theta 1e4 | All head dimensions rotated. |
| Convolution positional encoding | none | Convolution layers have no RoPE. |
| Sandwich normalization | `LFM3Block` | Per sub-layer: `norm → operator → post_norm → residual add`; separately for FFN. Four RMSNorm modules per block. |
| SwiGLU FFN | `_SwiGLU` | `W2(SiLU(W1(x)) * W3(x))`, no biases. |
| Tied embeddings | `HybridCausalLM` | `lm_head.weight is embeddings.token_embedding.weight`. |

Block residual computation:

\[
r = h,\quad h = r + \mathrm{PostOpNorm}(\mathrm{Operator}(\mathrm{OpNorm}(h)))
\]
\[
r = h,\quad h = r + \mathrm{PostFFNNorm}(\mathrm{FFN}(\mathrm{FFNNorm}(h)))
\]

## 4. Parameter-constrained configuration (Model H in this lab)

`configs/models/model_h.toml`:

| Field | Model H value | Change from LFM3-1.7B |
|---|---|---|
| `vocab_size` | 8192 (lab tokenizer, tied) | scaled 128000 → 8192 |
| `d_model` (hidden) | 160 | scaled 2048 → 160 |
| `ffn_hidden` (intermediate) | 600 | scaled 7680 → 600 (3.75× hidden, same ratio) |
| `n_layer` | 24 | preserved exactly |
| `layer_schedule` | exact published 24-layer schedule | preserved exactly |
| `n_head` | 4 | scaled 16 → 4 |
| `n_kv_head` | 2 | scaled 4 → 2 (GQA ratio 2:1 vs 4:1) |
| `head_dim` | 40 | scaled 128 → 40 |
| `conv_kernel` | 7 | preserved exactly |
| `conv_bias` | false | preserved |
| `sliding_window` | 256 | preserved exactly |
| `partial_rotary_factor` | 0.5 | preserved |
| `global_rope_theta` | 1000000 | preserved |
| `sliding_rope_theta` | 10000 | preserved |
| `use_sandwich_norm` | true | preserved |
| `norm` / `norm_eps` | RMSNorm, 1e-5 | preserved |
| `tie_word_embeddings` | true | preserved |
| `context_length` | 512 | lab training context; window still 256 |
| `dropout` | 0.0 | reference config has no dropout; lab default would add it |

Exact parameter count: **10,436,720** total = trainable (tied embedding
counted once, below the strict 12,000,000 budget):

| Component | Parameters |
|---|---:|
| Tied token embedding (8192 × 160) | 1,310,720 |
| Gated short convolution layers (13) | 1,345,760 |
| Sliding-window attention layers (5, incl. Q/K norms, gates) | 387,600 |
| Global attention layers (6, incl. Q/K norms, gates) | 465,120 |
| SwiGLU FFN (24 layers: 3 × 160 × 600) | 6,912,000 |
| Normalization (4 per block × 24 + final) | 15,520 |
| **Total** | **10,436,720** |

## 5. Architecture diagram

```mermaid
flowchart LR
    T[Token ids] --> E[Tied token embedding]
    E --> B0[0 conv]
    B0 --> B1[1 conv]
    B1 --> B2[2 global attention]
    B2 --> B3[3 conv]
    B3 --> B4[4 sliding attention w=256]
    B4 --> DOTS[... 13 conv / 5 sliding / 6 global ...]
    DOTS --> B23[23 conv]
    B23 --> FN[Final RMSNorm]
    FN --> LM[Tied LM head]
    LM --> L[Logits]

    subgraph CONV["Gated short conv (kernel 7)"]
      direction TB
      A1[Linear → B,C,X] --> A2[B*X]
      A2 --> A3[Causal depthwise Conv k=7]
      A3 --> A4[C*V]
      A4 --> A5[Linear out]
    end

    subgraph ATTN["Attention layer (sliding or global)"]
      direction TB
      Q1[Q/K/V projections] --> Q2[QK RMSNorm]
      Q2 --> Q3[RoPE: full θ=1e4 sliding / partial 0.5 θ=1e6 global]
      Q3 --> Q4[Causal + window mask]
      Q4 --> Q5[GQA softmax attention]
      Q5 --> Q6[per-head sigmoid gate]
      Q6 --> Q7[o_proj]
    end
```

## 6. Validation performed (tests/architectures/test_model_h.py)

The test suite checks: operator count and exact layer ordering; convolution
formula; causal convolution with no future-token leak; conv state cache equals
full-sequence output; local attention mask; full causal mask; GQA head
dimensions; per-head sigmoid gate; QK RMSNorm on head dimension; partial RoPE
on the first half of global heads; full RoPE for sliding layers; distinct
theta values; sandwich normalization residual ordering; SwiGLU formula; tied
embeddings; exact parameter count and budget; training forward/backward with
finite gradients; causality of the full model; incremental decoding matches
full-sequence forward (token-by-token and chunked); checkpoint save/load with
the central trainer; greedy generation; FP32 and available mixed-precision
forward/backward without NaN/Inf.

## 7. Implementation details that could not be verified online

The implementation follows the LFM3 description provided in the task
specification. Because network access is limited, the following details are
based on that specification and standard LFM2/LFM3 practice rather than line
comparison with `modeling_lfm3.py`:

- Gate/linear biases: Q/K/V/O, gate and Mamba-style projections are
  bias-free except the convolution bias, which is explicitly `false`.
- The attention sigmoid gate is computed by `Linear(hidden → n_head)` from the
  pre-attention hidden states and multiplies each query head before the output
  projection.
- Partial RoPE rotates the first `rotary_dims` channels of each head
  (frequency indices `0..half-1`), leaving the rest unchanged.
- The reference layer schedule was preserved exactly; no depth reduction was
  needed at this scale.
