"""Architecture A: Mamba-GQA Hybrid.

Composition (12 blocks over d_model 256):
- 8 genuine Mamba (S6) blocks at all layer indices not listed below,
- 4 full-attention GQA blocks (8 query heads / 4 KV heads, RoPE, RMSNorm,
  SwiGLU) placed at regularly distributed intervals (default 3, 7, 11).

Purpose: combine selective state-space modeling with periodic global
attention. Cited: Gu & Dao 2023 (Mamba); Ainslie et al. 2023 (GQA);
Su et al. 2021 (RoPE); Zhang & Sennrich 2019 (RMSNorm); Shazeer 2020 (GLU).
"""

from __future__ import annotations

import torch.nn as nn

from core.config.base import ModelConfig
from ..common.hybrid import HybridCausalLM

DEFAULT_GQA_LAYERS = [2, 5, 8, 11]


class MambaGQAModel(HybridCausalLM):
    """8 Mamba blocks + 4 GQA blocks (architecture A)."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        layers = []
        for index in range(config.n_layer):
            if index in gqa_layers:
                layers.append(self._gqa_block(config))
            else:
                layers.append(self._mamba_block(config))
        return nn.ModuleList(layers)

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        return {"mamba": config.n_layer - len(config.gqa_layers or DEFAULT_GQA_LAYERS),
                "gqa": len(config.gqa_layers or DEFAULT_GQA_LAYERS)}
