import math
import torch
from torch import nn
import torch.nn.functional as F

class GPT2Attention(nn.Module):
    """Manual causal multi-head self-attention with fused QKV projection."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_positions: int,
        dropout: float,
    ):
        super().__init__()
        if n_embd % n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(n_positions, n_positions, dtype=torch.bool))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, n_positions, n_positions),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape

        if sequence_length > self.causal_mask.size(-1):
            raise ValueError("Sequence length exceeds maximum context length")

        q, k, v = self.c_attn(x).split(self.n_embd, dim=-1)

        def split_heads(tensor):
            return tensor.view(
                batch_size,
                sequence_length,
                self.n_head,
                self.head_dim,
            ).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=True,
        )

        output = output.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.n_embd,
        )

        output = self.c_proj(output)
        output = self.resid_dropout(output)

        return output
