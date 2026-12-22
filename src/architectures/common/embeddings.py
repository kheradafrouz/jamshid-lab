"""Embedding modules.

- :class:`GPT2Embeddings` -- legacy-compatible token + learned absolute
  position embeddings (parameter names match frozen baseline checkpoints).
- :class:`TokenEmbedding` -- token-only embedding for the hybrid
  architectures (RoPE or architectural position handling; no position table).
"""

from __future__ import annotations

import torch
from torch import nn


class GPT2Embeddings(nn.Module):
    def __init__(self, vocab_size: int, n_positions: int, n_embd: int, dropout: float):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(n_positions, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length = input_ids.shape
        positions = torch.arange(
            sequence_length, device=input_ids.device, dtype=torch.long
        ).unsqueeze(0).expand(batch_size, -1)
        return self.dropout(
            self.token_embedding(input_ids) + self.position_embedding(positions)
        )


class TokenEmbedding(nn.Module):
    """Token-only embedding with dropout (no learned position table)."""

    def __init__(self, vocab_size: int, d_model: int, dropout: float):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.token_embedding(input_ids))
