"""Mamba-style Selective State Space (S6) blocks.

Faithful PyTorch implementation of the Mamba block (Gu & Dao, 2023,
"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"):

    x, z = in_proj(x)                       # [B,T,D] -> 2 * d_inner
    x  = SiLU(depthwise_causal_conv(x))     # short local mixing
    dt = softplus(dt_proj(x_proj(x)))       # input-dependent step size
    B, C = x_proj splits                    # input-dependent state gates
    h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
    y_t = <h_t, C_t> + D * x_t              # selective scan
    out = out_proj(y * SiLU(z))             # gated output

The selective scan is computed **exactly** (sequential recurrence over time)
in float32, chunked over time with gradient checkpointing so that the stored
activation graph stays small for long sequences. This deviates from the
official fused CUDA kernel only in speed, not in mathematics (verified by
``tests/numerical`` against the closed-form solution of the recurrence).

Deviations from the reference implementation (documented for research
integrity):
- No fused kernels; the scan is a plain PyTorch loop (see docs).
- ``A`` initialization follows the reference: A = -exp(A_log) with
  A_log = log(1..d_state) repeated over d_inner; ``D`` starts at ones.
- ``dt_proj`` bias is initialized so softplus(bias) ~ loguniform(dt_min, dt_max).
- Dropout is applied on the block output (residual branch) by the wrapping
  model block, not inside the scan.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _scan_chunk_forward(
    h: torch.Tensor,
    delta_chunk: torch.Tensor,
    x_chunk: torch.Tensor,
    B_chunk: torch.Tensor,
    C_chunk: torch.Tensor,
    A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the exact recurrence over one chunk of the sequence.

    h:          [B, E, N]   incoming state
    delta_chunk:[B, L, E]   input-dependent step sizes (post softplus)
    x_chunk:    [B, L, E]   scan inputs (post conv + SiLU)
    B_chunk:    [B, L, N]   selective B matrices
    C_chunk:    [B, L, N]   selective C matrices
    A:          [E, N]      (negative) state transition matrix

    Returns (y_chunk [B, L, E], h [B, E, N]).
    """
    dA = torch.exp(delta_chunk.unsqueeze(-1) * A)               # [B,L,E,N]
    dBx = delta_chunk.unsqueeze(-1) * B_chunk.unsqueeze(2) * x_chunk.unsqueeze(-1)
    states = []
    length = delta_chunk.shape[1]
    for t in range(length):
        h = dA[:, t] * h + dBx[:, t]
        states.append(h)
    H = torch.stack(states, dim=1)                              # [B,L,E,N]
    y = (H * C_chunk.unsqueeze(2)).sum(dim=-1)                  # [B,L,E]
    return y, h


def selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_log: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact selective scan (S6) with chunked gradient checkpointing.

    x:   [B, T, E]  scan input
    dt:  [B, T, E]  step sizes (already softplus-ed)
    A_log: [E, N]   log of |A| (A = -exp(A_log))
    B,C: [B, T, N]  selective matrices
    D:   [E]        skip (leaky) connection

    Returns y: [B, T, E].
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if x.ndim != 3 or dt.shape != x.shape:
        raise ValueError("x and dt must share shape [batch, sequence, inner]")
    if x.shape[1] == 0:
        raise ValueError("selective_scan requires a non-empty sequence")
    batch, seq_len, _ = x.shape
    A = -torch.exp(A_log.float())

    device_type = x.device.type
    ys: list[torch.Tensor] = []
    h = torch.zeros(batch, A.shape[0], A.shape[1], device=x.device, dtype=torch.float32)

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        delta_chunk = dt[:, start:end].float()
        x_chunk = x[:, start:end].float()
        B_chunk = B[:, start:end].float()
        C_chunk = C[:, start:end].float()
        if device_type == "cuda" and torch.is_grad_enabled() and x.requires_grad:
            from torch.utils.checkpoint import checkpoint

            y_chunk, h = checkpoint(
                _scan_chunk_forward,
                h,
                delta_chunk,
                x_chunk,
                B_chunk,
                C_chunk,
                A,
                use_reentrant=False,
            )
        else:
            y_chunk, h = _scan_chunk_forward(
                h, delta_chunk, x_chunk, B_chunk, C_chunk, A
            )
        ys.append(y_chunk)

    y = torch.cat(ys, dim=1)
    y = y + x.float() * D.float()
    return y.to(x.dtype)


class MambaCore(nn.Module):
    """Mamba (S6) core: projections, causal conv, selective scan, gating."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank
        self.dt_min = dt_min
        self.dt_max = dt_max

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,  # left-only padding; output is chopped
            bias=True,
        )

        self.x_proj = nn.Linear(
            self.d_inner, dt_rank + 2 * d_state, bias=False
        )
        self.dt_proj = nn.Linear(dt_rank, self.d_inner, bias=True)

        # A: [d_inner, d_state], initialized as log(1..d_state) repeated.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(
            self.d_inner, 1
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        self._init_dt()

    def _init_dt(self) -> None:
        """Reference initialization for dt_proj (mamba-minimal style)."""
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner)
            * (math.log(self.dt_max) - math.log(self.dt_min))
            + math.log(self.dt_min)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # inverse softplus
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d_model] (pre-normalized by the wrapping block)."""
        batch, seq_len, _ = x.shape

        xz = self.in_proj(x)                       # [B, T, 2*d_inner]
        x_scan, z = xz.chunk(2, dim=-1)            # [B, T, d_inner] each

        # Causal depthwise short convolution.
        x_conv = self.conv1d(x_scan.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Input-dependent SSM parameters.
        x_dbl = self.x_proj(x_conv)                # [B, T, dt_rank + 2N]
        dt_feat, B_mat, C_mat = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt_feat))     # [B, T, d_inner]

        y = selective_scan(
            x_conv, dt, self.A_log, B_mat, C_mat, self.D
        )                                          # [B, T, d_inner]

        y = y * F.silu(z)                          # gated output
        return self.out_proj(y)


class MambaBlock(nn.Module):
    """Pre-norm residual block wrapping :class:`MambaCore` (no FFN sublayer,
    matching the reference Mamba language model)."""

    def __init__(self, core: MambaCore, norm: nn.Module, dropout: float):
        super().__init__()
        self.norm = norm
        self.core = core
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.core(self.norm(x)))
