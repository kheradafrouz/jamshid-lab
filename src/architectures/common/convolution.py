"""Causal convolution modules.

- :class:`CausalDepthwiseConv1d` -- depthwise (per-channel) convolution with
  strict left padding; the output at position t depends only on inputs at
  positions <= t. Verified by causality tests.
- :class:`GatedShortConvBlock` -- gated short convolution sub-layer used by
  architecture C and the dual-path blocks of architecture F:
      h = DWConv_causal(x)
      y = h * silu(W_gate x)
      out = W_out(y)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalDepthwiseConv1d(nn.Module):
    """Depthwise causal 1-D convolution.

    Padding is applied strictly on the left (``kernel_size - 1``) so the
    layer never accesses future tokens. Operates on [B, T, D] inputs.
    """

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        if kernel_size % 2 == 0 and kernel_size > 1:
            # Even kernels are allowed (Mamba uses kernel 4) as long as the
            # padding rule above is honored; kept informational only.
            pass
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> [B, D, T]
        x_t = x.transpose(1, 2)
        padded = F.pad(x_t, (self.kernel_size - 1, 0))
        out = self.conv(padded)
        return out.transpose(1, 2)


class GatedShortConvBlock(nn.Module):
    """Gated causal short-convolution sub-layer (architecture C / F).

    x -> pre-norm -> [ DWConv(x) * silu(W_gate x) ] -> W_out -> dropout -> +residual
    """

    def __init__(self, d_model: int, kernel_size: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.dwconv = CausalDepthwiseConv1d(d_model, kernel_size)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_normed: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x_normed)
        h = h * torch.nn.functional.silu(self.gate_proj(x_normed))
        return self.dropout(self.out_proj(h))
