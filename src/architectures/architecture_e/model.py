"""Architecture E: Pure Mamba.

Composition (12 blocks over d_model 256):
- 12 genuine Mamba (S6) blocks, no attention of any kind.

Purpose: evaluate a pure selective state-space language model under the
same tokenizer, data pipeline, parameter budget and evaluation protocol as
every other architecture in the lab.
Cited: Gu & Dao 2023 (Mamba).
"""

from __future__ import annotations

import torch.nn as nn

from core.config.base import ModelConfig
from ..common.hybrid import HybridCausalLM


class PureMambaModel(HybridCausalLM):
    """12 Mamba blocks, no attention (architecture E)."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        layers = [self._mamba_block(config) for _ in range(config.n_layer)]
        return nn.ModuleList(layers)

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        return {"mamba": config.n_layer}
