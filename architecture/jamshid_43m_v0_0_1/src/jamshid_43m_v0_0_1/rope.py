"""Rotary Position Embedding using the Split-Half (NeoX) convention."""
from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Generate RoPE cosine/sine tensors.

    Args:
        head_dim: Attention head dimension. Must be positive and even.
        max_position_embeddings: Number of supported positions. Valid position
            IDs are in [0, max_position_embeddings - 1].
        base: RoPE frequency base.

    `position_ids` may be [S] (shared across the batch) or [B, S] (per sample).
    Returned cosine and sine tensors have shape [1, 1, S, D] or [B, 1, S, D].
    No position cache is kept in v1; values are computed once by the full model
    and shared across all Transformer blocks.
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        if not isinstance(head_dim, int) or head_dim <= 0 or head_dim % 2:
            raise ValueError("head_dim must be a positive even integer")
        if not isinstance(max_position_embeddings, int) or max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be a positive integer")
        if base <= 0:
            raise ValueError("base must be positive")

        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = float(base)

        exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        inv_freq = 1.0 / (self.base ** exponent)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        seq_len: int | None = None,
        device: torch.device | str | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is None:
            if seq_len is None:
                raise ValueError("seq_len is required when position_ids is not provided")
            if not isinstance(seq_len, int) or seq_len <= 0:
                raise ValueError("seq_len must be a positive integer")
            if seq_len > self.max_position_embeddings:
                raise ValueError(
                    f"seq_len={seq_len} exceeds maximum supported length "
                    f"{self.max_position_embeddings}"
                )
            target_device = torch.device(device) if device is not None else self.inv_freq.device
            positions = torch.arange(seq_len, device=target_device, dtype=torch.float32)
            batch_shape = False
        else:
            if not isinstance(position_ids, torch.Tensor):
                raise TypeError("position_ids must be a torch.Tensor")
            if position_ids.ndim not in (1, 2):
                raise ValueError("position_ids must have shape [S] or [B, S]")
            if position_ids.numel() == 0:
                raise ValueError("position_ids must not be empty")
            target_device = (
                torch.device(device) if device is not None else position_ids.device
            )
            positions = position_ids.to(device=target_device, dtype=torch.float32)
            batch_shape = positions.ndim == 2

            if seq_len is not None and positions.shape[-1] != seq_len:
                raise ValueError(
                    f"seq_len={seq_len} does not match position_ids length "
                    f"{positions.shape[-1]}"
                )

            if not torch.isfinite(positions).all():
                raise ValueError("position_ids must contain only finite values")
            if (positions < 0).any() or (positions >= self.max_position_embeddings).any():
                raise ValueError(
                    "position_ids must be in the range "
                    f"[0, {self.max_position_embeddings - 1}]"
                )
            if not torch.equal(positions, positions.round()):
                raise ValueError("position_ids must contain integer-valued positions")

        inv_freq = self.inv_freq.to(device=target_device, dtype=torch.float32)
        angles = positions.unsqueeze(-1) * inv_freq
        # Split-Half convention: repeat each frequency across the two halves.
        angles = torch.cat((angles, angles), dim=-1)
        cos = angles.cos()
        sin = angles.sin()

        if batch_shape:
            return cos.unsqueeze(1), sin.unsqueeze(1)  # [B, 1, S, D]
        return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, "
            f"max_position_embeddings={self.max_position_embeddings}, "
            f"base={self.base}"
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the final dimension using Split-Half pairing."""
    if x.shape[-1] % 2:
        raise ValueError("the final dimension of x must be even")
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q and K; V is intentionally not part of this function.

    Q/K convention: [B, H, S, D]. Cos/sin are broadcastable as
    [1, 1, S, D] or [B, 1, S, D].
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must have shape [B, H, S, D]")
    if q.shape != k.shape:
        raise ValueError(f"q and k must have identical shapes; got {q.shape} and {k.shape}")
    if q.shape[-1] % 2:
        raise ValueError("head dimension must be even")
    expected_tail = (q.shape[-2], q.shape[-1])
    for name, tensor in (("cos", cos), ("sin", sin)):
        if tensor.ndim != 4 or tuple(tensor.shape[-2:]) != expected_tail:
            raise ValueError(
                f"{name} must have shape [1|B, 1, S, D] with trailing "
                f"dimensions {expected_tail}; got {tuple(tensor.shape)}"
            )
        if tensor.shape[0] not in (1, q.shape[0]) or tensor.shape[1] != 1:
            raise ValueError(f"{name} has incompatible batch/head dimensions")

    cos_q = cos.to(device=q.device, dtype=q.dtype)
    sin_q = sin.to(device=q.device, dtype=q.dtype)
    cos_k = cos.to(device=k.device, dtype=k.dtype)
    sin_k = sin.to(device=k.device, dtype=k.dtype)
    q_out = q * cos_q + rotate_half(q) * sin_q
    k_out = k * cos_k + rotate_half(k) * sin_k
    return q_out, k_out
