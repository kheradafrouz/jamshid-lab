"""Gated DeltaNet core (Yang et al., 2024).

Supports two execution backends:

- reference: PyTorch recurrent implementation with native autograd.
- triton: Triton recurrent implementation with custom first-order backward.

Both backends share the same parameterization and recurrence.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def l2_normalize(
    x: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    norm = x.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    return (x.float() / norm).to(x.dtype)


class GatedDeltaNetCore(nn.Module):
    """Gated DeltaNet core with selectable execution backend."""

    SUPPORTED_BACKENDS = {"reference", "triton"}

    def __init__(
        self,
        d_model: int,
        n_head: int = 4,
        head_dim: int = 64,
        dropout: float = 0.0,
        backend: str = "triton",
    ):
        super().__init__()

        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported DeltaNet backend: {backend}. "
                f"Supported: {sorted(self.SUPPORTED_BACKENDS)}"
            )

        inner = n_head * head_dim

        if inner != d_model:
            raise ValueError(
                f"n_head * head_dim ({inner}) must equal d_model ({d_model})"
            )

        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = head_dim
        self.backend = backend

        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        self.beta_proj = nn.Linear(d_model, n_head, bias=True)
        self.decay_proj = nn.Linear(d_model, n_head, bias=True)

        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        nn.init.zeros_(self.beta_proj.bias)
        nn.init.zeros_(self.decay_proj.bias)

    def set_backend(self, backend: str) -> None:
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported DeltaNet backend: {backend}"
            )

        self.backend = backend

    def _project_inputs(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        H = self.n_head
        hd = self.head_dim

        q = self.q_proj(x).view(batch, seq_len, H, hd)
        k = self.k_proj(x).view(batch, seq_len, H, hd)
        v = self.v_proj(x).view(batch, seq_len, H, hd)

        q = l2_normalize(q)
        k = l2_normalize(k)

        beta = torch.sigmoid(
            self.beta_proj(x)
        ).unsqueeze(-1)

        alpha = torch.exp(
            -F.softplus(self.decay_proj(x))
        ).unsqueeze(-1)

        return q, k, v, beta, alpha

    def _forward_reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:

        batch, seq_len, H, hd = q.shape

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        beta = beta.transpose(1, 2)
        alpha = alpha.transpose(1, 2)

        state = torch.zeros(
            batch,
            H,
            hd,
            hd,
            device=q.device,
            dtype=torch.float32,
        )

        outputs = []

        for t in range(seq_len):

            kt = k[:, :, t].float()
            vt = v[:, :, t].float()
            qt = q[:, :, t].float()

            bt = beta[:, :, t].float()
            at = alpha[:, :, t].float()

            # Gated decay.
            state = at.unsqueeze(-1) * state

            # Delta-rule correction.
            sk = torch.matmul(
                state,
                kt.unsqueeze(-1),
            )

            state = state - bt.unsqueeze(-1) * torch.matmul(
                sk,
                kt.unsqueeze(-2),
            )

            # Write new association.
            state = state + bt.unsqueeze(-1) * torch.matmul(
                vt.unsqueeze(-1),
                kt.unsqueeze(-2),
            )

            # Read memory.
            out_t = torch.matmul(
                state,
                qt.unsqueeze(-1),
            ).squeeze(-1)

            outputs.append(out_t.to(output_dtype))

        return (
            torch.stack(outputs, dim=2)
            .transpose(1, 2)
            .contiguous()
        )


    
    def _forward_triton(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:

        if q.device.type != "cuda":
            raise RuntimeError("Triton backend requires CUDA.")

        if self.head_dim != 64:
            raise ValueError(
                "Current Triton implementation requires head_dim=64."
            )

        from .kernels.triton.recurrent_optimized import (
            gated_delta_recurrent_optimized,
        )

        return gated_delta_recurrent_optimized(
            q,
            k,
            v,
            beta,
            alpha,
            rows_per_program=4,
        )



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                "Expected input shape [batch, sequence, d_model]."
            )

        q, k, v, beta, alpha = self._project_inputs(x)

        if self.backend == "reference":
            o = self._forward_reference(
                q,
                k,
                v,
                beta,
                alpha,
                x.dtype,
            )

        elif self.backend == "triton":
            o = self._forward_triton(
                q,
                k,
                v,
                beta,
                alpha,
            )

        else:
            raise RuntimeError(
                f"Invalid backend state: {self.backend}"
            )

        batch, seq_len, _, _ = o.shape

        o = o.reshape(
            batch,
            seq_len,
            self.d_model,
        )

        o = o * F.silu(self.gate_proj(x))

        return self.dropout(self.out_proj(o))

class GatedDeltaNetBlock(nn.Module):
    """Pre-norm DeltaNet block with feed-forward network."""

    def __init__(
        self,
        core: GatedDeltaNetCore,
        norm: nn.Module,
        ffn: nn.Module,
        norm2: nn.Module,
        dropout: float,
    ):
        super().__init__()

        self.norm = norm
        self.core = core
        self.dropout = nn.Dropout(dropout)

        self.norm2 = norm2
        self.ffn = ffn
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x + self.dropout(
            self.core(self.norm(x))
        )

        x = x + self.dropout2(
            self.ffn(self.norm2(x))
        )

        return x