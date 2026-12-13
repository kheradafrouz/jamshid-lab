"""SwiGLU feed-forward network with fused Gate/Up projection."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    """SwiGLU MLP: down_proj(SiLU(gate) * up)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(intermediate_size, int) or intermediate_size <= 0:
            raise ValueError("intermediate_size must be a positive integer")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_up_proj = nn.Linear(
            hidden_size, 2 * intermediate_size, bias=bias
        )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected input [B, S, {self.hidden_size}], got {tuple(x.shape)}"
            )
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        return self.down_proj(hidden)
