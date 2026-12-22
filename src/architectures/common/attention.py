"""Attention modules.

- :class:`GQAAttention` -- grouped-query attention with RoPE, causal masking
  and optional sliding window, used by architectures A/B/C/F. Bias-free
  projections (RMSNorm convention) and scaled dot-product attention.
- :class:`GPT2Attention` -- legacy-compatible GPT-2 attention (fused biased
  QKV projection, learned absolute positions handled by the embedding layer).
  Parameter names match the frozen legacy checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .positional_encoding import apply_rope, build_rope_cache


class GQAAttention(nn.Module):
    """Grouped-query multi-head causal self-attention.

    n_head query heads share n_kv_head key/value heads (n_head % n_kv_head == 0).
    Rotary embeddings are applied to q and k. When ``window_size`` is > 0,
    attention is restricted to the last ``window_size`` positions (sliding
    window), implemented with an additive causal+window mask.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        dropout: float,
        rope_theta: float = 10000.0,
        window_size: int = 0,
        n_positions: int = 512,
    ):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        self.d_model = d_model
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = d_model // n_head
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.kv_head_dim = self.head_dim
        self.window_size = int(window_size)
        self.rope_theta = rope_theta
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_head * self.kv_head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_head * self.kv_head_dim, bias=False)
        self.o_proj = nn.Linear(n_head * self.head_dim, d_model, bias=False)

        self._cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._mask_cache: torch.Tensor | None = None
        self._n_positions = n_positions

    # -- caches ------------------------------------------------------------

    def _rope_cache(self, seq_len: int, device, dtype):
        if (
            self._cache is None
            or self._cache[0].shape[0] < seq_len
            or self._cache[0].device != device
        ):
            # Build caches outside torch.inference_mode so they stay usable
            # during later autograd-enabled training passes.
            with torch.inference_mode(False):
                self._cache = build_rope_cache(
                    self._n_positions, self.head_dim, self.rope_theta, device=device
                )
        cos, sin = self._cache
        return cos[:seq_len].to(dtype), sin[:seq_len].to(dtype)

    def _window_mask(self, seq_len: int, device, dtype) -> torch.Tensor | None:
        if self.window_size <= 0:
            return None
        if self._mask_cache is None or (
            self._mask_cache.shape[-1] != seq_len
            or self._mask_cache.device != device
            or self._mask_cache.dtype != dtype
        ):
            with torch.inference_mode(False):
                positions = torch.arange(seq_len, device=device)
                diff = positions.view(-1, 1) - positions.view(1, -1)  # q - k
                allowed = (diff >= 0) & (diff < self.window_size)
                mask = torch.zeros(seq_len, seq_len, dtype=dtype, device=device)
                mask = mask.masked_fill(~allowed, float("-inf"))
                self._mask_cache = mask
        return self._mask_cache

    # -- forward -----------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        if seq_len > self._n_positions:
            raise ValueError("Sequence length exceeds maximum context length")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        cos, sin = self._rope_cache(seq_len, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # The additive mask must use the projected query dtype under autocast.
        attn_mask = self._window_mask(seq_len, q.device, q.dtype)
        attention_kwargs = {
            "attn_mask": attn_mask,
            "dropout_p": self.dropout if self.training else 0.0,
            "is_causal": attn_mask is None,
        }
        if self.n_kv_head != self.n_head:
            # Newer PyTorch SDPA kernels support GQA directly, avoiding the
            # repeat_interleave allocation of expanded K/V tensors. Retain a
            # compatible fallback for the project's torch>=2.1 baseline.
            try:
                out = F.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True, **attention_kwargs
                )
            except TypeError:  # enable_gqa is absent on older torch versions
                repeat = self.n_head // self.n_kv_head
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(repeat, dim=1),
                    v.repeat_interleave(repeat, dim=1), **attention_kwargs
                )
        else:
            out = F.scaled_dot_product_attention(q, k, v, **attention_kwargs)

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return self.o_proj(out)


class GPT2Attention(nn.Module):
    """Legacy-compatible GPT-2 causal attention (fused biased QKV)."""

    def __init__(self, n_embd: int, n_head: int, n_positions: int, dropout: float):
        super().__init__()
        if n_embd % n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.n_positions = int(n_positions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape
        if sequence_length > self.n_positions:
            raise ValueError("Sequence length exceeds maximum context length")

        q, k, v = self.c_attn(x).split(self.n_embd, dim=-1)

        def split_heads(tensor):
            return tensor.view(
                batch_size, sequence_length, self.n_head, self.head_dim
            ).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=True,
        )

        output = output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.n_embd
        )
        output = self.c_proj(output)
        output = self.resid_dropout(output)
        return output
