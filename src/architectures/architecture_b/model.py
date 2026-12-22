"""Architecture B: Gated DeltaNet-GQA-Mamba Hybrid.

Composition (12 blocks over d_model 256):
- 6 Gated DeltaNet blocks (recurrent associative memory with delta-rule
  writes and a multiplicative forgetting gate),
- 4 full-attention GQA blocks (8 query heads / 4 KV heads, RoPE, SwiGLU),
- 2 Mamba (S6) blocks.

Default layer layout: DeltaNet at 0, 1, 2, 4, 5, 8; GQA at 3, 7, 9, 11;
Mamba at 6, 10. The exact assignment comes from config lists
(``gqa_layers``, ``mamba_layers``); every other index is a DeltaNet block.

Purpose: investigate the combination of recurrent associative memory
(DeltaNet), selective state-space modeling (Mamba) and global attention.
Cited: Schlag et al. 2021 (DeltaNet); Yang et al. 2024 (Gated DeltaNet);
Gu & Dao 2023 (Mamba); Ainslie et al. 2023 (GQA).
"""

from __future__ import annotations

import torch.nn as nn

from core.config.base import ModelConfig
from ..common.deltanet import GatedDeltaNetBlock, GatedDeltaNetCore
from ..common.feedforward import make_ffn
from ..common.normalization import RMSNorm
from ..common.hybrid import HybridCausalLM

DEFAULT_GQA_LAYERS = [3, 7, 9, 11]
DEFAULT_MAMBA_LAYERS = [6, 10]


class GatedDeltaNetGQAMambaModel(HybridCausalLM):
    """6 Gated DeltaNet + 4 GQA + 2 Mamba blocks (architecture B)."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        mamba_layers = set(config.mamba_layers or DEFAULT_MAMBA_LAYERS)
        overlap = gqa_layers & mamba_layers
        if overlap:
            raise ValueError(f"GQA and Mamba layer indices overlap: {overlap}")
        layers = []
        for index in range(config.n_layer):
            if index in gqa_layers:
                layers.append(self._gqa_block(config))
            elif index in mamba_layers:
                layers.append(self._mamba_block(config))
            else:
                layers.append(self._deltanet_block(config))
        return nn.ModuleList(layers)

    def _deltanet_block(self, config: ModelConfig) -> nn.Module:
        core = GatedDeltaNetCore(
            d_model=config.d_model,
            n_head=config.deltanet_heads,
            head_dim=config.deltanet_head_dim,
        )
        norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn = make_ffn(config, config.dropout)
        block = GatedDeltaNetBlock(core, norm, ffn, ffn_norm, config.dropout)
        block.block_kind = "deltanet"
        return block

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        mamba_layers = set(config.mamba_layers or DEFAULT_MAMBA_LAYERS)
        special = len(gqa_layers) + len(mamba_layers)
        return {"deltanet": config.n_layer - special,
                "gqa": len(gqa_layers), "mamba": len(mamba_layers)}
