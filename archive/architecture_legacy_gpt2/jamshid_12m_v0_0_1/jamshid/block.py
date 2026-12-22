from torch import nn
from .attention import GPT2Attention
from .layer_norm import GPT2LayerNorm
from .mlp import GPT2MLP


class GPT2Block(nn.Module):
    """Pre-LayerNorm GPT-2 transformer block."""

    def __init__(self, n_embd: int, n_head: int, n_positions: int,
                 dropout: float, layer_norm_epsilon: float):
        super().__init__()
        self.ln_1 = GPT2LayerNorm(n_embd, layer_norm_epsilon)
        self.attn = GPT2Attention(n_embd, n_head, n_positions, dropout)
        self.ln_2 = GPT2LayerNorm(n_embd, layer_norm_epsilon)
        self.mlp = GPT2MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
