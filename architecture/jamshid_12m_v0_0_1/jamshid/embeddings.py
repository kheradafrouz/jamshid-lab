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
