"""RMSNorm with FP32 internal arithmetic."""
from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization over the final dimension.

    The learnable scale is kept in FP32 under the intended autocast policy.
    The returned tensor has the same dtype as the input.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"dim must be a positive integer; got {dim!r}")
        if eps <= 0:
            raise ValueError(f"eps must be positive; got {eps!r}")
        self.dim = dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("RMSNorm input must be a torch.Tensor")
        if not x.is_floating_point():
            raise TypeError(f"RMSNorm requires a floating-point input; got {x.dtype}")
        if x.ndim < 1 or x.shape[-1] != self.dim:
            actual = tuple(x.shape)
            raise ValueError(
                f"Expected the final input dimension to be {self.dim}; got shape {actual}"
            )

        input_dtype = x.dtype
        x_fp32 = x.float()
        mean_square = x_fp32.square().mean(dim=-1, keepdim=True)
        normalized = x_fp32 * torch.rsqrt(mean_square + self.eps)
        output = normalized * self.weight.float()
        return output.to(dtype=input_dtype)
