from dataclasses import dataclass


@dataclass(frozen=True)
class GPT2Config:
    vocab_size: int = 8192
    n_positions: int = 512
    n_embd: int = 256
    n_layer: int = 12
    n_head: int = 8
    dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.n_positions <= 0:
            raise ValueError("n_positions must be positive")
        if self.n_embd <= 0 or self.n_layer <= 0 or self.n_head <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon must be positive")
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be positive")
