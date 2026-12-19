import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .config import GPT2Config
from .embeddings import GPT2Embeddings
from .block import GPT2Block
from .layer_norm import GPT2LayerNorm


class GPT2Model(nn.Module):
    """Decoder-only GPT-2-style causal language model."""

    def __init__(self, config: Optional[GPT2Config] = None):
        super().__init__()
        self.config = config or GPT2Config()

        self.embeddings = GPT2Embeddings(
            self.config.vocab_size,
            self.config.n_positions,
            self.config.n_embd,
            self.config.dropout,
        )
        self.h = nn.ModuleList([
            GPT2Block(
                self.config.n_embd,
                self.config.n_head,
                self.config.n_positions,
                self.config.dropout,
                self.config.layer_norm_epsilon,
            )
            for _ in range(self.config.n_layer)
        ])
        self.ln_f = GPT2LayerNorm(
            self.config.n_embd, self.config.layer_norm_epsilon
        )
        self.lm_head = nn.Linear(
            self.config.n_embd, self.config.vocab_size, bias=False
        )

        self.apply(self._init_weights)
        self._init_residual_projections()

        # Tie only after initialization, so the shared embedding is initialized once.
        self.lm_head.weight = self.embeddings.token_embedding.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight, mean=0.0, std=self.config.initializer_range
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight, mean=0.0, std=self.config.initializer_range
            )
        elif isinstance(module, GPT2LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _init_residual_projections(self):
        residual_std = self.config.initializer_range / math.sqrt(
            2 * self.config.n_layer
        )
        for block in self.h:
            nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=residual_std)

    def forward(self, input_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        if input_ids.size(1) == 0:
            raise ValueError("input sequence must not be empty")
        if input_ids.size(1) > self.config.n_positions:
            raise ValueError("Sequence length exceeds maximum context length")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input_ids contains an ID outside the vocabulary")

        x = self.embeddings(input_ids)
        for block in self.h:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            if labels.dtype != torch.long:
                raise TypeError("labels must have dtype torch.long")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {"loss": loss, "logits": logits}

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if not trainable_only or p.requires_grad
        )
