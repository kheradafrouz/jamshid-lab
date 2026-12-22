"""Feed-forward networks.

- :class:`GPT2MLP` -- the legacy-compatible GPT-2 MLP (4x expansion, fused
  tanh-approximation GELU, biases). Kept parameter-name identical
  (``c_fc``/``c_proj``) to the frozen baseline checkpoints.
- :class:`SwiGLU` -- gated linear unit feed-forward used by the hybrid
  architectures (no biases, RMSNorm convention).
"""

from __future__ import annotations

import math

import torch
from torch import nn


def new_gelu(x: torch.Tensor) -> torch.Tensor:
    """GPT-2 GELU (tanh approximation), kept identical to the legacy baseline."""
    return 0.5 * x * (
        1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))
    )


class GPT2MLP(nn.Module):
    """Legacy-compatible GPT-2 MLP: Linear(4x, bias) -> GELU -> Linear(bias)."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=True)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(new_gelu(self.c_fc(x))))


class SwiGLU(nn.Module):
    """SwiGLU feed-forward: down( silu(gate(x)) * up(x) ).

    No biases; parameter-efficient gating per Shazeer (2020).
    """

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        if d_model <= 0 or hidden <= 0:
            raise ValueError("d_model and hidden must be positive")
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def make_ffn(cfg, dropout: float) -> nn.Module:
    """Build the feed-forward module from a ModelConfig-like object."""
    if cfg.ffn_type == "gelu":
        if cfg.ffn_hidden != 4 * cfg.d_model:
            raise ValueError(
                "ffn_type='gelu' expects ffn_hidden == 4 * d_model "
                f"(got {cfg.ffn_hidden} vs {4 * cfg.d_model})"
            )
        return GPT2MLP(cfg.d_model, dropout)
    if cfg.ffn_type == "swiglu":
        return SwiGLU(cfg.d_model, cfg.ffn_hidden)
    raise ValueError(f"Unknown ffn_type: {cfg.ffn_type!r}")
