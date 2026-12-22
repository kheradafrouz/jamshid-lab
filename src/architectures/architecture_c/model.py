"""Architecture C: Local-Global Conv-Mamba-GQA Hybrid.

Composition (12 blocks over d_model 256):
- 4 gated causal short-convolution blocks (local pattern extraction),
- 4 genuine Mamba (S6) blocks (recurrent sequence modeling),
- 4 full-attention GQA blocks (8 query heads / 4 KV heads, RoPE, SwiGLU)
  (global token interaction).

Default layer layout: conv at 0, 1, 4, 5; Mamba at 2, 6, 8, 10; GQA at
3, 7, 9, 11 (local layers early, global attention distributed).

The convolution path is strictly causal (left-only padding) with a
configurable kernel size (``conv_kernel``), and is gated as
``DWConv(x) * silu(W_gate x)`` followed by a pointwise projection.
Cited: Gu & Dao 2023 (Mamba); Ainslie et al. 2023 (GQA).
"""

from __future__ import annotations

import torch.nn as nn

from core.config.base import ModelConfig
from ..common.convolution import GatedShortConvBlock
from ..common.feedforward import make_ffn
from ..common.normalization import RMSNorm
from ..common.hybrid import HybridCausalLM

DEFAULT_GQA_LAYERS = [3, 7, 9, 11]
DEFAULT_MAMBA_LAYERS = [2, 6, 8, 10]
DEFAULT_CONV_LAYERS = [0, 1, 4, 5]


class ConvMambaGQAModel(HybridCausalLM):
    """4 gated short-conv + 4 Mamba + 4 GQA blocks (architecture C)."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        mamba_layers = set(config.mamba_layers or DEFAULT_MAMBA_LAYERS)
        conv_layers = set(config.conv_layers or DEFAULT_CONV_LAYERS)
        overlap = (gqa_layers & mamba_layers) | (gqa_layers & conv_layers) | (
            mamba_layers & conv_layers
        )
        if overlap:
            raise ValueError(f"Layer indices overlap across block types: {overlap}")
        layers = []
        for index in range(config.n_layer):
            if index in gqa_layers:
                layers.append(self._gqa_block(config))
            elif index in mamba_layers:
                layers.append(self._mamba_block(config))
            elif index in conv_layers:
                layers.append(self._conv_block(config))
            else:
                raise ValueError(f"Layer {index} not assigned a block type")
        return nn.ModuleList(layers)

    def _conv_block(self, config: ModelConfig) -> nn.Module:
        core = GatedShortConvBlock(
            d_model=config.d_model,
            kernel_size=config.conv_kernel,
            dropout=config.dropout,
        )
        norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn = make_ffn(config, config.dropout)

        class ConvFFNBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = norm
                self.core = core
                self.dropout = nn.Dropout(config.dropout)
                self.norm2 = ffn_norm
                self.ffn = ffn
                self.dropout2 = nn.Dropout(config.dropout)
                self.block_kind = "conv"

            def forward(self, x):
                x = x + self.dropout(self.core(self.norm(x)))
                x = x + self.dropout2(self.ffn(self.norm2(x)))
                return x

        return ConvFFNBlock()

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        mamba_layers = set(config.mamba_layers or DEFAULT_MAMBA_LAYERS)
        conv_layers = set(config.conv_layers or DEFAULT_CONV_LAYERS)
        return {"gqa": len(gqa_layers), "mamba": len(mamba_layers),
                "conv": len(conv_layers)}
