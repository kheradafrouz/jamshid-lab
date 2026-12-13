
from dataclasses import dataclass


@dataclass(frozen=True)
class JamshidConfig:
    # Vocabulary
    vocab_size: int = 32768

    # Transformer dimensions
    hidden_size: int = 448
    num_layers: int = 12
    num_heads: int = 7
    intermediate_size: int = 1152

    # Sequence
    max_position_embeddings: int = 2048

    # Positional encoding
    rope_theta: float = 10000.0

    # Normalization
    norm_eps: float = 1e-6

    # Regularization
    attention_dropout: float = 0.0

    # Linear layers
    bias: bool = False

    # Weight tying
    tie_word_embeddings: bool = True

    # Initialization
    initializer_range: float = 0.02

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")

        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")

        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_heads"
            )

        if self.head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for split-half RoPE"
            )

        if self.max_position_embeddings <= 0:
            raise ValueError(
                "max_position_embeddings must be positive"
            )

        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")

        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be positive")

        if not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError(
                "attention_dropout must be in [0, 1)"
            )

        if self.initializer_range <= 0:
            raise ValueError(
                "initializer_range must be positive"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def parameter_count(self) -> int:
        """
        Expected parameter count for the complete model.

        Assumes:
        - No linear biases
        - RMSNorm has one scale parameter
        - Tied token embeddings and LM head
        """
        embedding = self.vocab_size * self.hidden_size

        attention_per_layer = (
            4 * self.hidden_size * self.hidden_size
        )

        mlp_per_layer = (
            3 * self.hidden_size * self.intermediate_size
        )

        norms_per_layer = 2 * self.hidden_size

        transformer = self.num_layers * (
            attention_per_layer
            + mlp_per_layer
            + norms_per_layer
        )

        final_norm = self.hidden_size

        output_head = (
            0 if self.tie_word_embeddings
            else self.vocab_size * self.hidden_size
        )

        return (
            embedding
            + transformer
            + final_norm
            + output_head
        )
