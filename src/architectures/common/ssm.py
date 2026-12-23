"""Mamba-style Selective State Space (S6) blocks.

Faithful PyTorch implementation of the Mamba block (Gu & Dao, 2023,
"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"):

    x, z = in_proj(x)
    x = SiLU(depthwise_causal_conv(x))
    dt = softplus(dt_proj(x_proj(x)))
    B, C = x_proj splits
    h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
    y_t = <h_t, C_t> + D * x_t
    out = out_proj(y * SiLU(z))

The selective scan supports two execution backends:
- ``torch``: exact chunked PyTorch reference implementation.
- ``triton``: fused Triton forward/backward selective-scan kernels.

The default backend is ``torch`` to preserve existing behavior.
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

    h:           [B, E, N] incoming state
    delta_chunk: [B, L, E] input-dependent step sizes
    x_chunk:     [B, L, E] scan inputs
    B_chunk:     [B, L, N] selective B matrices
    C_chunk:     [B, L, N] selective C matrices
    A:           [E, N] negative state transition matrix

    Returns:
        y_chunk: [B, L, E]
        h:       [B, E, N]
    """
    dA = torch.exp(delta_chunk.unsqueeze(-1) * A)
    dBx = (
        delta_chunk.unsqueeze(-1)
        * B_chunk.unsqueeze(2)
        * x_chunk.unsqueeze(-1)
    )

    states = []
    length = delta_chunk.shape[1]

    for t in range(length):
        h = dA[:, t] * h + dBx[:, t]
        states.append(h)

    H = torch.stack(states, dim=1)
    y = (H * C_chunk.unsqueeze(2)).sum(dim=-1)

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
    """Exact PyTorch selective scan with chunked gradient checkpointing.

    Args:
        x:     [B, T, E] scan input.
        dt:    [B, T, E] step sizes, already passed through softplus.
        A_log: [E, N] logarithm of |A|, where A = -exp(A_log).
        B:     [B, T, N] selective B matrices.
        C:     [B, T, N] selective C matrices.
        D:     [E] skip connection.
        chunk_size: Number of sequence positions per checkpoint chunk.

    Returns:
        Tensor with shape [B, T, E].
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

    h = torch.zeros(
        batch,
        A.shape[0],
        A.shape[1],
        device=x.device,
        dtype=torch.float32,
    )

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
                h,
                delta_chunk,
                x_chunk,
                B_chunk,
                C_chunk,
                A,
            )

        ys.append(y_chunk)

    y = torch.cat(ys, dim=1)
    y = y + x.float() * D.float()

    return y.to(x.dtype)


class MambaCore(nn.Module):
    """Mamba (S6) core with selectable PyTorch or Triton scan backend."""

    SUPPORTED_BACKENDS = frozenset({"torch", "triton"})

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 16,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        backend: str = "torch",
    ):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank
        self.dt_min = dt_min
        self.dt_max = dt_max

        self.set_backend(backend)

        self.in_proj = nn.Linear(
            d_model,
            2 * self.d_inner,
            bias=False,
        )

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )

        self.x_proj = nn.Linear(
            self.d_inner,
            dt_rank + 2 * d_state,
            bias=False,
        )

        self.dt_proj = nn.Linear(
            dt_rank,
            self.d_inner,
            bias=True,
        )

        # A: [d_inner, d_state], initialized as log(1..d_state).
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(
            self.d_inner,
            1,
        )

        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(
            self.d_inner,
            d_model,
            bias=False,
        )

        self._init_dt()

    def set_backend(self, backend: str) -> None:
        """Set the selective-scan execution backend.

        Supported values:
            ``torch``: PyTorch reference implementation.
            ``triton``: Triton CUDA implementation.
        """
        if backend not in self.SUPPORTED_BACKENDS:
            supported = ", ".join(sorted(self.SUPPORTED_BACKENDS))
            raise ValueError(
                f"Unsupported Mamba backend {backend!r}. "
                f"Expected one of: {supported}."
            )

        self.backend = backend

    def _init_dt(self) -> None:
        """Reference initialization for dt_proj (mamba-minimal style)."""
        dt_init_std = self.dt_rank ** -0.5

        nn.init.uniform_(
            self.dt_proj.weight,
            -dt_init_std,
            dt_init_std,
        )

        dt = torch.exp(
            torch.rand(self.d_inner)
            * (math.log(self.dt_max) - math.log(self.dt_min))
            + math.log(self.dt_min)
        )

        inv_dt = dt + torch.log(-torch.expm1(-dt))

        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def _selective_scan_torch(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Execute the PyTorch reference selective scan."""
        return selective_scan(
            x,
            dt,
            self.A_log,
            B,
            C,
            self.D,
        )

    def _selective_scan_triton(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Execute the Triton selective scan."""
        if not x.is_cuda:
            raise RuntimeError(
                "Mamba backend 'triton' requires CUDA tensors, "
                f"but received device {x.device}."
            )

        # Lazy import: the PyTorch backend does not require Triton
        # to be imported or initialized.
        from .kernels.mamba.autograd import selective_scan_triton

        return selective_scan_triton(
            x,
            dt,
            self.A_log,
            B,
            C,
            self.D,
        )

    def _selective_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch selective scan to the configured backend."""
        if self.backend == "torch":
            return self._selective_scan_torch(x, dt, B, C)

        if self.backend == "triton":
            return self._selective_scan_triton(x, dt, B, C)

        # Defensive guard in case the attribute is modified directly.
        raise RuntimeError(
            f"Invalid Mamba backend state: {self.backend!r}."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process x with shape [B, T, d_model]."""
        _, seq_len, _ = x.shape

        xz = self.in_proj(x)
        x_scan, z = xz.chunk(2, dim=-1)

        # Causal depthwise short convolution.
        x_conv = self.conv1d(
            x_scan.transpose(1, 2)
        )[..., :seq_len].transpose(1, 2)

        x_conv = F.silu(x_conv)

        # Input-dependent SSM parameters.
        x_dbl = self.x_proj(x_conv)

        dt_feat, B_mat, C_mat = torch.split(
            x_dbl,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )

        dt = F.softplus(self.dt_proj(dt_feat))

        y = self._selective_scan(
            x_conv,
            dt,
            B_mat,
            C_mat,
        )

        y = y * F.silu(z)

        return self.out_proj(y)


class MambaBlock(nn.Module):
    """Pre-norm residual block wrapping MambaCore."""

    def __init__(
        self,
        core: MambaCore,
        norm: nn.Module,
        dropout: float,
    ):
        super().__init__()

        self.norm = norm
        self.core = core
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.core(self.norm(x)))