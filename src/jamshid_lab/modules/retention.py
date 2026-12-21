"""RetNet-style multi-scale retention (Sun et al., 2023).

Faithful implementation of multi-scale retention:

    retention(X): Q, K, V = W_q x, W_k x, W_v x   (per head, no RoPE)
                  D[t, s] = gamma_h^(t-s)  for t >= s, else 0   (per head)
                  Y = ((Q K^T) * D) V            (parallel form)
                  Y = Y * silu(W_g x)            (value-output gate)
                  out = W_o Y

Per-head decays follow the reference implementation convention:
    gamma_h = 1 - decay_base ** -(5 + h),  h = 0..H-1
(the microsoft/unilm RetNet uses decay_base = 2, gamma_h = 1 - 2^-(5+h)).

Two mathematically equivalent execution modes are provided:
- ``parallel`` (default for training): materializes the [H, T, T] causal
  decay matrix, O(T^2) memory, fully parallel.
- ``recurrent``: step-wise state update S_t = gamma * S_{t-1} + k_t^T v_t,
  o_t = q_t S_t; used for verification and long-sequence inference studies.

Their numerical equivalence is verified in tests/architecture/test_retnet.py
(same weights, allclose at float64 tolerance on short sequences).

Deviations: none in the retention mechanism itself. The q-scaling
``head_dim ** -0.5`` follows the reference code; both modes apply it
identically so they remain equivalent.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MultiScaleRetention(nn.Module):
    """Multi-scale retention core (no pre-norm; handled by the block)."""

    def __init__(
        self,
        d_model: int,
        n_head: int = 8,
        decay_base: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        gammas = 1.0 - decay_base ** -(5.0 + torch.arange(n_head, dtype=torch.float32))
        self.register_buffer("gammas", gammas, persistent=False)
        self.dropout = nn.Dropout(dropout)

    # -- decay matrix ------------------------------------------------------

    def _decay_matrix(self, seq_len: int, device, dtype) -> torch.Tensor:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        rel = positions.view(-1, 1) - positions.view(1, -1)     # [T, T]
        causal = (rel >= 0).to(dtype)
        rel_clamped = rel.clamp(min=0)
        # [H, T, T]
        log_gamma = torch.log(self.gammas).to(torch.float32).view(-1, 1, 1)
        decay = torch.exp(rel_clamped.unsqueeze(0) * log_gamma) * causal.unsqueeze(0)
        return decay.to(dtype)

    # -- parallel mode ------------------------------------------------------

    def forward_parallel(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q = q * self.head_dim ** -0.5

        decay = self._decay_matrix(seq_len, x.device, q.dtype)   # [H, T, T]
        scores = torch.matmul(q, k.transpose(-1, -2))            # [B, H, T, T]
        scores = scores * decay.unsqueeze(0)
        y = torch.matmul(scores, v)                              # [B, H, T, hd]

        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return y

    # -- recurrent mode ------------------------------------------------------

    def forward_recurrent(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_head, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.n_head, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.n_head, self.head_dim)

        q = q * self.head_dim ** -0.5

        state = torch.zeros(
            batch, self.n_head, self.head_dim, self.head_dim,
            device=x.device, dtype=torch.float32,
        )
        outputs = []
        gammas = self.gammas.to(torch.float32).view(1, -1, 1, 1)
        for t in range(seq_len):
            state = gammas * state
            state = state + torch.matmul(
                k[:, t].float().unsqueeze(-1), v[:, t].float().unsqueeze(-2)
            )
            # state = k_t^T @ v_t, so the query row multiplies it on
            # the left: q_t @ state = (q_t dot k_t) * v_t.
            out_t = torch.matmul(
                q[:, t].float().unsqueeze(-2), state
            ).squeeze(-2)                                       # [B, H, hd]
            outputs.append(out_t.to(x.dtype))
        y = torch.stack(outputs, dim=1)                         # [B, T, H, hd]
        y = y.reshape(batch, seq_len, self.d_model)
        return y

    # -- gated forward -------------------------------------------------------

    def forward(self, x: torch.Tensor, mode: str = "parallel") -> torch.Tensor:
        if mode == "parallel":
            y = self.forward_parallel(x)
        elif mode == "recurrent":
            y = self.forward_recurrent(x)
        else:
            raise ValueError(f"Unknown retention mode: {mode!r}")
        y = y * F.silu(self.gate_proj(x))
        return self.dropout(self.out_proj(y))


class RetNetBlock(nn.Module):
    """Pre-norm RetNet block: retention sub-layer + SwiGLU feed-forward."""

    def __init__(self, core: MultiScaleRetention, norm: nn.Module,
                 ffn: nn.Module, norm2: nn.Module, dropout: float):
        super().__init__()
        self.norm = norm
        self.core = core
        self.dropout = nn.Dropout(dropout)
        self.norm2 = norm2
        self.ffn = ffn
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.core(self.norm(x)))
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x
