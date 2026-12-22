"""Architecture D: RetNet-Mamba Hybrid.

Composition (12 blocks over d_model 256):
- 6 RetNet multi-scale retention blocks (no standard self-attention),
- 6 genuine Mamba (S6) blocks.

Default layer layout: retention at 0, 2, 4, 6, 8, 10; Mamba at 1, 3, 5, 7,
9, 11 (alternating). The assignment comes from ``mamba_layers``; all other
indices are RetNet blocks.

Execution mode: training uses the parallel retention form (O(T^2) decay
matrix, exact); the recurrent form is provided and verified numerically
equivalent (see tests/architecture/test_retnet.py). Generation re-encodes
the full prefix each step (uniform strategy across all architectures), so
the parallel form remains mathematically consistent with step-wise
inference. No standard softmax self-attention is used anywhere in this
architecture.
Cited: Sun et al. 2023 (RetNet); Gu & Dao 2023 (Mamba).
"""

from __future__ import annotations

import torch.nn as nn

from core.config.base import ModelConfig
from ..common.feedforward import make_ffn
from ..common.normalization import RMSNorm
from ..common.retention import MultiScaleRetention, RetNetBlock
from ..common.hybrid import HybridCausalLM

DEFAULT_MAMBA_LAYERS = [1, 3, 5, 7, 9, 11]


class RetNetMambaModel(HybridCausalLM):
    """6 RetNet retention blocks + 6 Mamba blocks (architecture D)."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        mamba_layers = set(config.mamba_layers or DEFAULT_MAMBA_LAYERS)
        layers = []
        for index in range(config.n_layer):
            if index in mamba_layers:
                layers.append(self._mamba_block(config))
            else:
                layers.append(self._retnet_block(config))
        return nn.ModuleList(layers)

    def _retnet_block(self, config: ModelConfig) -> nn.Module:
        core = MultiScaleRetention(
            d_model=config.d_model,
            n_head=config.retnet_heads,
            decay_base=config.retnet_decay_base,
        )
        norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn = make_ffn(config, config.dropout)
        block = RetNetBlock(core, norm, ffn, ffn_norm, config.dropout)
        block.block_kind = "retnet"
        return block

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        mamba_layers = set(config.mamba_layers or DEFAULT_MAMBA_LAYERS)
        return {"retnet": config.n_layer - len(mamba_layers),
                "mamba": len(mamba_layers)}
