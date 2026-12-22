"""Shared scaffolding for the hybrid architectures (A-F).

:class:`HybridCausalLM` implements everything common to the six non-baseline
models:

- token-only embedding (no learned position table; position handling is
  architectural: RoPE for GQA layers, decay/recurrence elsewhere),
- a stack of blocks built by each architecture's ``build_layers``,
- a final RMSNorm,
- a (usually tied) LM head,
- the shared next-token loss contract ``forward(input_ids, labels) -> dict``.

Initialization policy (documented deviation from the heterogeneous reference
papers, applied uniformly for fair comparison):
- Linear weights ~ Normal(0, initializer_range); no biases on Linear layers
  inside hybrid blocks (RMSNorm convention).
- Every residual-branch output projection (``*.out_proj``, ``ffn.down_proj``,
  ``attn.o_proj``) is scaled to ``Normal(0, initializer_range / sqrt(2 * n_layer))``
  (GPT-2 style residual scaling).
- RMSNorm weights start at one; DeltaNet beta/decay biases start at zero;
  Mamba dt/A/D follow the reference Mamba initialization.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..config.base import ModelConfig
from ..modules.embeddings import TokenEmbedding
from ..modules.normalization import RMSNorm
from ..modules.ssm import MambaCore


class HybridCausalLM(nn.Module):
    """Base class for architectures A-F. Subclasses implement build_layers."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.architecture == "baseline":
            raise ValueError("HybridCausalLM is not for the baseline")
        self.config = config

        self.embeddings = TokenEmbedding(
            config.vocab_size, config.d_model, config.dropout
        )
        self.layers = self.build_layers(config)
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._init_weights()
        if config.weight_tying:
            self.lm_head.weight = self.embeddings.token_embedding.weight

        expected = self.expected_layer_composition(config)
        actual = self.layer_composition()
        if expected != actual:
            raise ValueError(
                f"Layer composition mismatch for {config.architecture}: "
                f"expected {expected}, built {actual}"
            )

    # -- construction ---------------------------------------------------------

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        raise NotImplementedError

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        raise NotImplementedError

    def layer_composition(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for layer in self.layers:
            name = getattr(layer, "block_kind", layer.__class__.__name__)
            counts[name] = counts.get(name, 0) + 1
        return counts

    # -- initialization ---------------------------------------------------------

    def _init_weights(self) -> None:
        config = self.config
        seen: set[int] = set()
        for module in self.modules():
            if id(module) in seen:
                continue
            seen.add(id(module))
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=config.initializer_range)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.normal_(module.weight, mean=0.0, std=config.initializer_range)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=config.initializer_range)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        residual_std = config.initializer_range / math.sqrt(2 * config.n_layer)
        scaled: set[int] = set()
        residual_suffixes = ("core.out_proj", "ffn.down_proj", "attn.o_proj", "out_proj")
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(residual_suffixes):
                if id(module) in scaled:
                    continue
                scaled.add(id(module))
                nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # The generic Linear initializer above intentionally initializes all
        # projections consistently, but Mamba's dt projection is a special
        # case: its weight and inverse-softplus bias encode a log-uniform
        # initial time-step distribution. Restore that reference initialization
        # after the generic pass so it is not silently overwritten.
        for module in self.modules():
            if isinstance(module, MambaCore):
                module._init_dt()

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._grad_ckpt = bool(enabled)

    def _forward_layers(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_grad_ckpt", False) and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            for block in self.layers:
                x = checkpoint(block, x, use_reentrant=False)
            return x
        for block in self.layers:
            x = block(x)
        return x

    # -- forward -----------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        if input_ids.size(1) == 0:
            raise ValueError("input sequence must not be empty")
        if input_ids.size(1) > self.config.context_length:
            raise ValueError("Sequence length exceeds maximum context length")

        x = self.embeddings(input_ids)
        x = self._forward_layers(x)
        x = self.final_norm(x)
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

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if not trainable_only or p.requires_grad
        )

    # -- shared block builders ------------------------------------------------------

    def _mamba_block(self, config: ModelConfig) -> nn.Module:
        from ..modules.ssm import MambaBlock, MambaCore

        core = MambaCore(
            d_model=config.d_model,
            d_state=config.mamba_d_state,
            d_conv=config.mamba_d_conv,
            expand=config.mamba_expand,
            dt_rank=config.mamba_dt_rank,
            dt_min=config.mamba_dt_min,
            dt_max=config.mamba_dt_max,
        )
        norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        block = MambaBlock(core, norm, config.dropout)
        block.block_kind = "mamba"
        return block

    def _gqa_block(self, config: ModelConfig) -> nn.Module:
        from ..modules.attention import GQAAttention
        from ..modules.feedforward import make_ffn

        attn = GQAAttention(
            d_model=config.d_model,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            dropout=config.dropout,
            rope_theta=config.rope_theta,
            window_size=config.sliding_window,
            n_positions=config.context_length,
        )
        norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn = make_ffn(config, config.dropout)
        block = _AttentionFFNBlock(attn, norm, ffn, ffn_norm, config.dropout,
                                   kind="gqa")
        return block


class _AttentionFFNBlock(nn.Module):
    """Pre-norm block: attention-like sub-layer + feed-forward sub-layer."""

    def __init__(self, attn: nn.Module, norm: nn.Module, ffn: nn.Module,
                 norm2: nn.Module, dropout: float, kind: str):
        super().__init__()
        self.norm = norm
        self.attn = attn
        self.dropout = nn.Dropout(dropout)
        self.norm2 = norm2
        self.ffn = ffn
        self.dropout2 = nn.Dropout(dropout)
        self.block_kind = kind

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm(x)))
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x
