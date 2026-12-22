"""Model H: parameter-constrained LFM3 text backbone (Liquid AI).

This is a faithful, scaled-down implementation of the published LFM3
*text-only* backbone (tri-hybrid: gated short convolution + sliding-window
attention + global attention), constrained to <= 12,000,000 parameters.
It is not an exact reproduction of the 1.7B checkpoint and contains no
multimodal (audio/image/video) components.

Reference architecture (Liquid AI, LFM3-1.7B-Base):
- hidden_size = 2048, intermediate_size = 7680, 24 layers,
  16 query heads / 4 KV heads, head_dim = 128, vocab 128000,
  sliding_window = 256, conv_L_cache = 7, conv_bias = false,
  norm_eps = 1e-5, partial_rotary_factor = 0.5,
  global_rope_theta = 1e6, sliding_rope_theta = 1e4,
  use_sandwich_norm = true, tie_word_embeddings = true.
- Layer schedule (24): conv, conv, full, conv, sliding, conv, full, conv,
  sliding, conv, full, conv, sliding, conv, full, conv, sliding, conv, full,
  conv, sliding, conv, full, conv -> 13 conv, 5 sliding, 6 global.

Scaled configuration (configs/models/model_h.toml):
- vocab 8192 (laboratory tokenizer; tied embeddings), hidden 160,
  intermediate 600, 24 layers with the exact original schedule, 4 query
  heads / 2 KV heads, head_dim 40, sliding window 256, kernel 7.
- All architectural operations are preserved: gated short conv
  (B*X -> causal depthwise conv k=7 -> *C), head-wise sigmoid attention
  gate, per-head QK RMSNorm, partial RoPE (factor 0.5, theta 1e6) for
  global attention, full RoPE (theta 1e4) for sliding attention, sandwich
  normalization (operator/FFN pre-norm + post-norm), SwiGLU FFN.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from architectures.common.hybrid import HybridCausalLM
from architectures.common.normalization import RMSNorm
from core.config.base import ModelConfig

# Published 24-layer operator schedule of LFM3-1.7B-Base.
LFM3_LAYER_SCHEDULE = [
    "conv", "conv", "full_attention", "conv", "sliding_attention",
    "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv",
]


class LFM3GatedShortConv(nn.Module):
    """LFM3 gated short convolution with causal depthwise kernel.

    [B, C, X] = Linear(x)
    G = B * X
    V = CausalDepthwiseConv(G)      # kernel 7, groups = hidden_size
    Y = C * V
    out = Linear(Y)
    """

    def __init__(self, d_model: int, kernel_size: int = 7, conv_bias: bool = False):
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=conv_bias
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_gate, c_gate, x_val = self.in_proj(x).chunk(3, dim=-1)
        g = b_gate * x_val
        # Strictly causal left padding; crop keeps output length == T.
        g_t = g.transpose(1, 2)
        padded = F.pad(g_t, (self.kernel_size - 1, 0))
        v = self.conv(padded).transpose(1, 2)
        return self.out_proj(c_gate * v)

    def forward_cached(self, x: torch.Tensor, state: torch.Tensor | None = None):
        """Incremental step with cached convolution input state [B, k-1, D]."""
        batch, seq_len, _ = x.shape
        b_gate, c_gate, x_val = self.in_proj(x).chunk(3, dim=-1)
        g = b_gate * x_val
        if state is None or state.shape[1] != self.kernel_size - 1:
            state = torch.zeros(
                batch, self.kernel_size - 1, self.d_model, device=x.device, dtype=g.dtype
            )
        combined = torch.cat([state, g], dim=1)  # [B, k-1+T, D]
        v = self.conv(combined.transpose(1, 2)).transpose(1, 2)  # valid conv -> T outputs
        new_state = combined[:, -(self.kernel_size - 1):].detach() if self.kernel_size > 1 else state
        return self.out_proj(c_gate * v), new_state


class LFM3Attention(nn.Module):
    """Grouped-query attention with QK RMSNorm, RoPE (full or partial),
    head-wise sigmoid output gate, causal masking and optional sliding window.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        head_dim: int,
        rope_theta: float,
        rotary_dims: int,
        sliding_window: int = 0,
        qk_norm: bool = True,
        attn_gate: bool = True,
        norm_eps: float = 1e-5,
        dropout: float = 0.0,
        max_positions: int = 512,
    ):
        super().__init__()
        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if rotary_dims <= 0 or rotary_dims % 2 != 0 or rotary_dims > head_dim:
            raise ValueError(
                "rotary_dims must be a positive even number <= head_dim"
            )
        self.d_model = d_model
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.rotary_dims = rotary_dims
        self.window_size = int(sliding_window)
        self.qk_norm = bool(qk_norm)
        self.attn_gate = bool(attn_gate)
        self.max_positions = int(max_positions)
        self.dropout = float(dropout)

        self.q_proj = nn.Linear(d_model, n_head * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_head * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_head * head_dim, bias=False)
        self.o_proj = nn.Linear(n_head * head_dim, d_model, bias=False)
        if self.qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=norm_eps)
        if self.attn_gate:
            self.gate_proj = nn.Linear(d_model, n_head, bias=False)

        half = rotary_dims // 2
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / rotary_dims)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._mask_cache: dict[tuple, torch.Tensor] = {}

    # -- rotary embeddings ---------------------------------------------------

    def _rope(self, x: torch.Tensor, positions: torch.Tensor):
        """Apply (partial) rotary embedding to x [B, H, T, D]."""
        angles = torch.outer(positions.to(torch.float32), self.inv_freq.to(x.device))
        cos = angles.cos().to(x.dtype).unsqueeze(0).unsqueeze(0)  # [1,1,T,half]
        sin = angles.sin().to(x.dtype).unsqueeze(0).unsqueeze(0)
        rd = self.rotary_dims
        half = rd // 2
        x_rot = x[..., :rd]
        x1, x2 = x_rot[..., :half], x_rot[..., half:rd]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        rotated = torch.cat((out1, out2), dim=-1)
        if rd < self.head_dim:
            return torch.cat((rotated, x[..., rd:]), dim=-1)
        return rotated

    # -- masks ---------------------------------------------------------------

    def _build_mask(self, q_len: int, k_len: int, q_offset: int, k_offset: int,
                    device, dtype) -> torch.Tensor:
        key = (q_len, k_len, q_offset, k_offset, device, dtype)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            q_pos = torch.arange(q_offset, q_offset + q_len, device=device).view(-1, 1)
            k_pos = torch.arange(k_offset, k_offset + k_len, device=device).view(1, -1)
            allowed = k_pos <= q_pos
            if self.window_size > 0:
                allowed = allowed & ((q_pos - k_pos) < self.window_size)
            mask = torch.zeros(q_len, k_len, device=device, dtype=dtype)
            mask = mask.masked_fill(~allowed, float("-inf"))
            self._mask_cache[key] = mask
        return mask

    # -- forward -------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        cache: dict[str, Any] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ):
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_head, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_head, self.head_dim)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        positions = torch.arange(start_pos, start_pos + seq_len, device=x.device)
        q = self._rope(q.transpose(1, 2), positions)  # [B, H, T, D]
        k = self._rope(k.transpose(1, 2), positions)  # [B, Hkv, T, D]
        v = v.transpose(1, 2)

        new_cache = None
        if cache is not None and cache.get("k") is not None:
            prev_k, prev_v = cache["k"].to(k.dtype), cache["v"].to(v.dtype)
            k_all = torch.cat([prev_k, k], dim=2)
            v_all = torch.cat([prev_v, v], dim=2)
        else:
            k_all, v_all = k, v

        k_len = k_all.shape[2]
        k_offset = start_pos + seq_len - k_len
        k_offset = max(0, k_offset)

        if self.window_size > 0:
            mask = self._build_mask(seq_len, k_len, start_pos, k_offset, q.device, q.dtype)
            is_causal = False
        elif cache is not None and k_len > seq_len:
            mask = self._build_mask(seq_len, k_len, start_pos, k_offset, q.device, q.dtype)
            is_causal = False
        else:
            mask = None
            is_causal = True

        dropout_p = self.dropout if self.training else 0.0
        if self.n_kv_head != self.n_head:
            try:
                out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=mask, dropout_p=dropout_p,
                    is_causal=is_causal, enable_gqa=True,
                )
            except TypeError:  # older PyTorch without enable_gqa
                repeat = self.n_head // self.n_kv_head
                out = F.scaled_dot_product_attention(
                    q, k_all.repeat_interleave(repeat, dim=1),
                    v_all.repeat_interleave(repeat, dim=1),
                    attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal,
                )
        else:
            out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=mask, dropout_p=dropout_p,
                is_causal=is_causal,
            )

        if self.attn_gate:
            gate = torch.sigmoid(self.gate_proj(x))  # [B, T, n_head]
            out = out * gate.transpose(1, 2).unsqueeze(-1)

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.n_head * self.head_dim)
        out = self.o_proj(out)

        if use_cache:
            if self.window_size > 0 and k_len > self.window_size:
                k_store = k_all[:, :, -self.window_size:]
                v_store = v_all[:, :, -self.window_size:]
            else:
                k_store = k_all
                v_store = v_all
            new_cache = {"k": k_store.detach(), "v": v_store.detach()}
            return out, new_cache
        return out


class LFM3Block(nn.Module):
    """LFM3 decoder block with sandwich normalization and SwiGLU FFN."""

    def __init__(self, config: ModelConfig, operator_type: str):
        super().__init__()
        d = config.d_model
        eps = config.rms_norm_epsilon
        self.operator_type = operator_type
        self.block_kind = operator_type
        self.use_sandwich_norm = bool(config.use_sandwich_norm)

        self.operator_norm = RMSNorm(d, eps=eps)
        head_dim = config.head_dim or (d // config.n_head)
        if operator_type == "conv":
            self.operator: nn.Module = LFM3GatedShortConv(
                d, kernel_size=config.conv_kernel, conv_bias=config.conv_bias
            )
        elif operator_type == "sliding_attention":
            self.operator = LFM3Attention(
                d_model=d,
                n_head=config.n_head,
                n_kv_head=config.n_kv_head,
                head_dim=head_dim,
                rope_theta=config.sliding_rope_theta or config.rope_theta,
                rotary_dims=head_dim,  # full RoPE for sliding-window layers
                sliding_window=config.sliding_window,
                qk_norm=config.qk_norm,
                attn_gate=config.attn_gate,
                norm_eps=eps,
                dropout=config.dropout,
                max_positions=config.context_length,
            )
        elif operator_type == "full_attention":
            partial = config.partial_rotary_factor
            rotary_dims = int(round(head_dim * partial))
            self.operator = LFM3Attention(
                d_model=d,
                n_head=config.n_head,
                n_kv_head=config.n_kv_head,
                head_dim=head_dim,
                rope_theta=config.global_rope_theta or config.rope_theta,
                rotary_dims=rotary_dims,  # partial RoPE for global layers
                sliding_window=0,
                qk_norm=config.qk_norm,
                attn_gate=config.attn_gate,
                norm_eps=eps,
                dropout=config.dropout,
                max_positions=config.context_length,
            )
        else:
            raise ValueError(f"Unknown LFM3 operator type: {operator_type!r}")

        if self.use_sandwich_norm:
            self.post_operator_norm = RMSNorm(d, eps=eps)
        self.ffn_norm = RMSNorm(d, eps=eps)
        self.ffn = _SwiGLU(d, config.ffn_hidden)
        if self.use_sandwich_norm:
            self.post_ffn_norm = RMSNorm(d, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.operator(self.operator_norm(x))
        if self.use_sandwich_norm:
            h = self.post_operator_norm(h)
        x = residual + h

        residual = x
        h = self.ffn(self.ffn_norm(x))
        if self.use_sandwich_norm:
            h = self.post_ffn_norm(h)
        return residual + h

    def forward_cached(self, x: torch.Tensor, cache: dict[str, Any] | None = None,
                       start_pos: int = 0):
        residual = x
        h_in = self.operator_norm(x)
        if isinstance(self.operator, LFM3GatedShortConv):
            state = cache.get("conv_state") if isinstance(cache, dict) else None
            op_out, new_state = self.operator.forward_cached(h_in, state)
            new_cache = {"conv_state": new_state}
        else:
            op_out, new_cache = self.operator(
                h_in, cache=cache, start_pos=start_pos, use_cache=True
            )
        if self.use_sandwich_norm:
            op_out = self.post_operator_norm(op_out)
        x = residual + op_out

        residual = x
        f = self.ffn(self.ffn_norm(x))
        if self.use_sandwich_norm:
            f = self.post_ffn_norm(f)
        return residual + f, new_cache


class _SwiGLU(nn.Module):
    """Gated SiLU feed-forward: W2(SiLU(W1(x)) * W3(x))."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LFM3TextModel(HybridCausalLM):
    """Text-only LFM3 backbone scaled to the 12M parameter budget."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        schedule = list(config.layer_schedule or LFM3_LAYER_SCHEDULE)
        return nn.ModuleList([LFM3Block(config, op) for op in schedule])

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        schedule = list(config.layer_schedule or LFM3_LAYER_SCHEDULE)
        counts: dict[str, int] = {}
        for op in schedule:
            counts[op] = counts.get(op, 0) + 1
        return counts

    @torch.no_grad()
    def forward_incremental(self, input_ids: torch.Tensor,
                            cache: list[dict[str, Any] | None] | None = None,
                            start_pos: int = 0):
        """Autoregressive forward using conv state and attention KV caches."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        total = start_pos + input_ids.shape[1]
        if total > self.config.context_length:
            raise ValueError("Sequence length exceeds maximum context length")
        x = self.embeddings.token_embedding(input_ids)
        new_cache: list[dict[str, Any] | None] = []
        for index, block in enumerate(self.layers):
            layer_cache = None if cache is None else cache[index]
            x, layer_cache = block.forward_cached(x, layer_cache, start_pos)
            new_cache.append(layer_cache)
        x = self.final_norm(x)
        return self.lm_head(x), new_cache
