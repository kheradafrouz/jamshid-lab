"""GPT-2 baseline (reference architecture for all comparisons).

This is a port of the frozen ``architecture/jamshid_12m_v0_0_1`` package.
Module and parameter names are **identical** to the legacy implementation so
that the existing trained checkpoints under
``laboratory/training/v0.1/runs/jamshid_12m_v0_0_1/`` load with
``load_state_dict(..., strict=True)``:

- ``embeddings.token_embedding`` / ``embeddings.position_embedding``
- ``h.{i}.ln_1 / h.{i}.attn / h.{i}.ln_2 / h.{i}.mlp``
- ``ln_f``, ``lm_head``

The token embedding and the LM head share weights (weight tying), as in the
legacy model. Standard GPT-2 initialization: Normal(0, initializer_range)
for linear weights and embeddings, zero biases, unit LayerNorm scale, and
residual output projections scaled by 1/sqrt(2 * n_layer).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..config.base import ModelConfig
from ..modules.attention import GPT2Attention
from ..modules.embeddings import GPT2Embeddings
from ..modules.feedforward import GPT2MLP


class GPT2LayerNorm(nn.Module):
    """GPT-2 LayerNorm with learnable scale and bias (legacy-compatible)."""

    def __init__(self, n_embd: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.bias = nn.Parameter(torch.zeros(n_embd))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        x_hat = (x - mean) * torch.rsqrt(variance + self.eps)
        return x_hat * self.weight + self.bias


class GPT2Block(nn.Module):
    """Pre-LayerNorm GPT-2 transformer block (legacy-compatible)."""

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


class GPT2Model(nn.Module):
    """Decoder-only GPT-2-style causal language model (baseline)."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        config = config or ModelConfig(architecture="baseline")
        if config.architecture != "baseline":
            raise ValueError("GPT2Model requires architecture='baseline'")
        self.config = config

        n_positions = config.n_positions or config.context_length
        n_embd = config.n_embd or config.d_model

        self.embeddings = GPT2Embeddings(
            config.vocab_size, n_positions, n_embd, config.dropout
        )
        self.h = nn.ModuleList([
            GPT2Block(
                n_embd,
                config.n_head,
                n_positions,
                config.dropout,
                config.layer_norm_epsilon,
            )
            for _ in range(config.n_layer)
        ])
        self.ln_f = GPT2LayerNorm(n_embd, config.layer_norm_epsilon)
        self.lm_head = nn.Linear(n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        self._init_residual_projections()

        # Tie only after initialization, so the shared embedding is
        # initialized exactly once (legacy behaviour).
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

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._grad_ckpt = bool(enabled)

    def _forward_layers(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_grad_ckpt", False) and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            for block in self.h:
                x = checkpoint(block, x, use_reentrant=False)
            return x
        for block in self.h:
            x = block(x)
        return x

    def forward(self, input_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        if input_ids.size(1) == 0:
            raise ValueError("input sequence must not be empty")
        if input_ids.size(1) > (self.config.n_positions or self.config.context_length):
            raise ValueError("Sequence length exceeds maximum context length")

        x = self.embeddings(input_ids)
        x = self._forward_layers(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            if labels.dtype != torch.long:
                raise TypeError("labels must have dtype torch.long")
            loss = F.cross_entropy(
                logits[:, :-1, :].transpose(1, 2),
                labels[:, 1:],
                ignore_index=-100,
            )

        return {"loss": loss, "logits": logits}

    def layer_composition(self) -> dict[str, int]:
        return {"gpt2_block": len(self.h)}

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if not trainable_only or p.requires_grad
        )
