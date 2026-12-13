"""Pre-Norm Transformer block used by Jamshid Model Core v1."""
from __future__ import annotations

import torch
from torch import nn

from .attention import CausalSelfAttention
from .mlp import SwiGLU
from .normalization import RMSNorm


class TransformerBlock(nn.Module):
    """One Pre-Norm decoder block with attention and SwiGLU residual paths."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        norm_eps: float = 1e-6,
        attention_dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.attn_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.attention = CausalSelfAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            dropout=attention_dropout,
            bias=bias,
        )
        self.mlp_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.mlp = SwiGLU(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            bias=bias,
        )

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

        residual = x
        x = self.attn_norm(x)
        x = self.attention(x, cos, sin)
        x = residual + x

        residual = x
        x = self.mlp_norm(x)
        x = self.mlp(x)
        x = residual + x
        return x
