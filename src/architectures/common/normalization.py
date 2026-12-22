"""Normalization layers.

- :class:`RMSNorm` (Zhang & Sennrich, 2019) used by the SSM / retention /
  DeltaNet / GQA hybrids. No bias, re-scale invariant.
- :func:`make_norm` factory honoring ``norm_type`` from :class:`ModelConfig`.

The GPT-2 baseline uses plain ``nn.LayerNorm`` for state-dict compatibility
with the frozen legacy checkpoints (parameters named ``weight``/``bias``).
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization without bias.

    y = x / sqrt(mean(x^2) + eps) * weight
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (x * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"eps={self.eps}"


def make_norm(dim: int, norm_type: str, eps: float) -> nn.Module:
    if norm_type == "rmsnorm":
        return RMSNorm(dim, eps=eps)
    if norm_type == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    raise ValueError(f"Unknown norm_type: {norm_type!r}")
