import math
import torch
from torch import nn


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
                batch_size, sequence_length, self.n_head, self.head_dim
            ).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :sequence_length, :sequence_length]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        output = torch.matmul(weights, v)
        output = output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.n_embd
        )
        return self.resid_dropout(self.c_proj(output))
