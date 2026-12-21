"""Rotary position embeddings (RoPE, Su et al. 2021).

Used by GQA attention blocks in architectures A/B/C/F. The baseline GPT-2
model intentionally does *not* use RoPE (it has learned absolute positions).
"""

from __future__ import annotations

import torch


def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0,
                     device=None, dtype: torch.dtype = torch.float32):
    """Return (cos, sin) caches of shape [seq_len, head_dim/2]."""
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)  # [seq_len, half]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to a tensor of shape [B, H, T, D].

    ``cos``/``sin`` must have shape [T, D/2]; they are broadcast over batch
    and heads. Positions are assumed to start at 0 for the given chunk
    (full-sequence re-encoding, matching the generation strategy of the lab).
    """
    seq_len, half = cos.shape[-2], cos.shape[-1]
    if x.shape[-1] != 2 * half:
        raise ValueError("x head dimension must equal 2 * cos.shape[-1]")
    if x.shape[-2] != seq_len:
        raise ValueError("sequence length mismatch between x and RoPE cache")

    x1 = x[..., 0:half]
    x2 = x[..., half:2 * half]
    cos = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, T, half]
    sin = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat((out1, out2), dim=-1)
