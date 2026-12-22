"""Gated DeltaNet core (Yang et al., 2024, "Gated Delta Networks").

Faithful recurrent implementation of the gated delta-rule memory:

    q_t, k_t = l2norm(W_q x_t), l2norm(W_k x_t)     # per head
    beta_t   = sigmoid(W_b x_t)                    # write strength, per head
    alpha_t  = exp(-softplus(W_a x_t))             # decay gate, per head
    S_t      = alpha_t * (S_{t-1} - beta_t (S_{t-1} k_t) k_t^T) + beta_t v_t k_t^T
    o_t      = S_t q_t                             # S: [D_v, D_k] per head
    out      = W_o ( o * silu(W_g x) )

The delta-rule update is gradient descent on || S k_t - v_t ||^2 with rate
beta_t (Schlag et al., 2021); the gate alpha_t adds multiplicative forgetting
(the "gated" variant). State is initialized to zero at the start of every
sequence and the recurrence is identical at training and inference time
(full-sequence re-encoding).

Documented deviations from the reference (FLA / Gated DeltaNet paper):
- The decay gate alpha is a **per-head scalar** rather than per-channel;
  this matches the head-structured state used here and keeps parallel /
  recurrent semantics trivially consistent.
- No depthwise convolution preprocessing of q/k/v inside the DeltaNet core
  (the lab provides dedicated convolution blocks in architectures C/F).
- Training runs the exact sequential recurrence (no chunkwise form); a
  chunkwise-parallel kernel is left as future work and documented as such.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    norm = x.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    return (x.float() / norm).to(x.dtype)


class GatedDeltaNetCore(nn.Module):
    """Gated DeltaNet core (no pre-norm; handled by the wrapping block)."""

    def __init__(
        self,
        d_model: int,
        n_head: int = 4,
        head_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner = n_head * head_dim
        if inner != d_model:
            raise ValueError(
                f"n_head * head_dim ({inner}) must equal d_model ({d_model})"
            )
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = head_dim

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        H, hd = self.n_head, self.head_dim

        q = self.q_proj(x).view(batch, seq_len, H, hd)
        k = self.k_proj(x).view(batch, seq_len, H, hd)
        v = self.v_proj(x).view(batch, seq_len, H, hd)

        q = l2_normalize(q)
        k = l2_normalize(k)

        beta = torch.sigmoid(self.beta_proj(x)).unsqueeze(-1)         # [B,T,H,1]
        alpha = torch.exp(-F.softplus(self.decay_proj(x))).unsqueeze(-1)

        q = q.transpose(1, 2)   # [B,H,T,hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        beta = beta.transpose(1, 2)     # [B,H,T,1]
        alpha = alpha.transpose(1, 2)

        state = torch.zeros(
            batch, H, hd, hd, device=x.device, dtype=torch.float32
        )
        outputs = []
        for t in range(seq_len):
            kt = k[:, :, t].float()   # [B,H,hd]
            vt = v[:, :, t].float()   # [B,H,hd]
            qt = q[:, :, t].float()
            bt = beta[:, :, t].float()   # [B,H,1]
            at = alpha[:, :, t].float()  # [B,H,1]

            # Gated decay on the memory state.
            state = at.unsqueeze(-1) * state
            # Delta-rule correction: remove the previous association of kt.
            sk = torch.matmul(state, kt.unsqueeze(-1))     # [B,H,hd,1]
            state = state - bt.unsqueeze(-1) * torch.matmul(
                sk, kt.unsqueeze(-2)
            )
            # Write the new association.
            state = state + bt.unsqueeze(-1) * torch.matmul(
                vt.unsqueeze(-1), kt.unsqueeze(-2)
            )
            out_t = torch.matmul(state, qt.unsqueeze(-1)).squeeze(-1)  # [B,H,hd]
            outputs.append(out_t.to(x.dtype))

        # stack -> [B, H, T, hd]; transpose -> [B, T, H, hd] before flattening.
        o = (
            torch.stack(outputs, dim=2)
            .transpose(1, 2)
            .contiguous()
            .reshape(batch, seq_len, self.d_model)
        )
        o = o * F.silu(self.gate_proj(x))
        return self.dropout(self.out_proj(o))


class GatedDeltaNetBlock(nn.Module):
    """Pre-norm Gated DeltaNet block: core sub-layer + SwiGLU feed-forward."""

    def __init__(self, core: GatedDeltaNetCore, norm: nn.Module,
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
