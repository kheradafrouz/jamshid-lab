"""Causal multi-head self-attention using PyTorch SDPA."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .rope import apply_rotary_emb


class CausalSelfAttention(nn.Module):
    """Causal MHA with fused QKV projection and externally supplied RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(num_heads, int) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for Split-Half RoPE")
        self.dropout = float(dropout)

        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected input [B, S, {self.hidden_size}], got {tuple(x.shape)}"
            )
        batch_size, seq_len, _ = x.shape
        if seq_len <= 0:
            raise ValueError("sequence length must be positive")

        qkv = self.qkv_proj(x)
        qkv = qkv.view(
            batch_size, seq_len, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q, k = apply_rotary_emb(q, k, cos, sin)

        dropout_p = self.dropout if self.training else 0.0
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_size
        )
        return self.o_proj(attended)
