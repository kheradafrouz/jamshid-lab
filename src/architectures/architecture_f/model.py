"""Architecture F: DPGM - Dual-Path Gated Mamba with Sliding-Window GQA.

Autonomous experimental architecture designed by the research agent after
implementing and analyzing A-E. Full design rationale lives in
``docs/ARCHITECTURE_F_DESIGN.md`` (summary below).

Idea
----
Instead of *serially* mixing mechanisms (A/B/C/D), each dual-path block runs
two complementary sequence modelers **in parallel** on the same pre-normed
stream and fuses them with a learned per-channel gate:

    y_mamba = MambaS6(x)            # cheap global recurrent mixing
    y_conv  = GatedShortConv(x)    # precise local n-gram mixing
    g       = sigmoid(W_merge x)    # per-channel routing, in [0, 1]
    out     = (1 - g) * y_mamba + g * y_conv

Three sliding-window GQA layers (window 128, 8 q / 4 KV heads, RoPE) act as
precise local-global retrieval checkpoints at layers 3, 7, 11; the remaining
layers are 6 dual-path blocks and 3 plain Mamba blocks.

Why it should work
------------------
- E shows pure recurrence loses precise local copying; conv fixes that
  cheaply (C), but serial placement forces a hard choice per layer. The
  per-channel gate lets the model *learn* which temporal resolution each
  feature needs at every position.
- A shows a few global attention layers suffice for retrieval-style tasks
  in this parameter regime; sliding-window restricts their cost and forces
  long-range duty onto the SSM path.
- Parameter budget is kept inside ~0.5% of the baseline by narrowing the
  Mamba path (d_inner 512, d_state 16) and small SwiGLU feedforwards.

Limitations
-----------
- The parallel dual path doubles per-block compute versus a plain Mamba
  block (still linear in T).
- No experimental superiority claim: this design needs controlled
  benchmarking on the target corpus and hardware.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from core.config.base import ModelConfig
from ..common.convolution import GatedShortConvBlock
from ..common.feedforward import make_ffn
from ..common.normalization import RMSNorm
from ..common.hybrid import HybridCausalLM

DEFAULT_GQA_LAYERS = [3, 7, 11]
DEFAULT_DUALPATH_LAYERS = [0, 1, 2, 4, 5, 6]
# Plain Mamba layers = the rest: 8, 9, 10.


class DualPathBlock(nn.Module):
    """Pre-norm dual-path block: gated parallel (Mamba | conv) + FFN."""

    def __init__(self, mamba_core, conv_core, merge_proj, norm,
                 ffn, norm2, dropout: float):
        super().__init__()
        self.norm = norm
        self.mamba = mamba_core
        self.conv = conv_core
        self.merge_proj = merge_proj
        self.dropout = nn.Dropout(dropout)
        self.norm2 = norm2
        self.ffn = ffn
        self.dropout2 = nn.Dropout(dropout)
        self.block_kind = "dualpath"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        y_mamba = self.mamba(h)
        y_conv = self.conv(h)
        gate = torch.sigmoid(self.merge_proj(h))
        fused = (1.0 - gate) * y_mamba + gate * y_conv
        x = x + self.dropout(fused)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


class DualPathGatedMambaModel(HybridCausalLM):
    """6 dual-path gated (Mamba|Conv) + 3 sliding-window GQA + 3 Mamba."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        from ..common.ssm import MambaCore

        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        dualpath_layers = set(config.dualpath_layers or DEFAULT_DUALPATH_LAYERS)
        overlap = gqa_layers & dualpath_layers
        if overlap:
            raise ValueError(f"Layer indices overlap in architecture F: {overlap}")

        layers = []
        for index in range(config.n_layer):
            if index in gqa_layers:
                layers.append(self._gqa_block(config))
            elif index in dualpath_layers:
                layers.append(self._dualpath_block(config))
            else:
                layers.append(self._mamba_block(config))
        return nn.ModuleList(layers)

    def _dualpath_block(self, config: ModelConfig) -> nn.Module:
        from ..common.ssm import MambaCore

        mamba_core = MambaCore(
            d_model=config.d_model,
            d_state=config.mamba_d_state,
            d_conv=config.mamba_d_conv,
            expand=config.mamba_expand,
            dt_rank=config.mamba_dt_rank,
            dt_min=config.mamba_dt_min,
            dt_max=config.mamba_dt_max,
        )
        conv_core = GatedShortConvBlock(
            d_model=config.d_model,
            kernel_size=config.conv_kernel,
            dropout=0.0,  # single shared residual dropout on the fused output
        )
        merge_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_epsilon)
        ffn = make_ffn(config, config.dropout)
        return DualPathBlock(mamba_core, conv_core, merge_proj, norm,
                             ffn, ffn_norm, config.dropout)

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        gqa_layers = set(config.gqa_layers or DEFAULT_GQA_LAYERS)
        dualpath_layers = set(config.dualpath_layers or DEFAULT_DUALPATH_LAYERS)
        return {"gqa": len(gqa_layers), "dualpath": len(dualpath_layers),
                "mamba": config.n_layer - len(gqa_layers) - len(dualpath_layers)}
