
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import JamshidConfig
from .normalization import RMSNorm
from .rope import RotaryEmbedding
from .block import TransformerBlock
from .initialization import initialize_model


class JamshidModel(nn.Module):

    def __init__(self, config: JamshidConfig):
        super().__init__()

        self.config = config

        # Token embeddings
        self.token_embeddings = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )

        # Rotary positional embeddings
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_size=config.hidden_size,
                num_heads=config.num_heads,
                intermediate_size=config.intermediate_size,
                norm_eps=config.norm_eps,
                attention_dropout=config.attention_dropout,
                bias=config.bias,
            )
            for _ in range(config.num_layers)
        ])

        # Final normalization
        self.final_norm = RMSNorm(
            config.hidden_size,
            eps=config.norm_eps,
        )

        # Language modeling head
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        # Initialize parameters
        initialize_model(
            self,
            initializer_range=config.initializer_range,
        )

        # Weight tying
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]"
            )

        batch_size, seq_len = input_ids.shape

        if seq_len == 0:
            raise ValueError("Sequence length cannot be zero")

        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum {self.config.max_position_embeddings}"
            )

        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")

        if input_ids.numel() > 0:
            if (
                torch.any(input_ids < 0)
                or torch.any(input_ids >= self.config.vocab_size)
            ):
                raise ValueError("input_ids contains invalid token IDs")

        # Token embeddings
        x = self.token_embeddings(input_ids)

        # RoPE
        cos, sin = self.rotary_emb(
            seq_len=seq_len,
            device=input_ids.device,
        )

        # Transformer
        for layer in self.layers:
            x = layer(x, cos, sin)

        # Final normalization
        x = self.final_norm(x)

        # Language modeling head
        logits = self.lm_head(x)

        loss = None

        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must have the same shape as input_ids"
                )

            if labels.dtype != torch.long:
                raise TypeError("labels must have dtype torch.long")

            # Next-token prediction:
            # logits at position t predict token at position t+1.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            if shift_labels.numel() == 0:
                raise ValueError(
                    "At least two tokens are required for loss calculation"
                )

            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {
            "logits": logits,
            "loss": loss,
        }

    def get_num_parameters(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
        )

    def get_num_trainable_parameters(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
