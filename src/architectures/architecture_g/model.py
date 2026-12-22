"""Architecture G: Gated Dual-Scale Convolution-Attention Hybrid.

Research hypothesis (see docs/architectures/model_g.md)
------------------------------------------------------
Available evidence for this laboratory: all seven earlier models sit at
~11.7M parameters, but A/B/D/E rely on step-by-step recurrent loops
(Mamba S6, DeltaNet, RetNet) that are exact yet slow without fused kernels,
while E (pure recurrence) lacks precise local copying and C/F add short
convolutions as a local fix. F's parallel dual-path block pays both the
Mamba and convolution costs in every block.

G addresses the *compute* limitation of recurrence and the *locality*
limitation of pure attention: every token-mixing layer is either a
parallelizable gated dual-scale short convolution (kernels 3 and 7 with a
learned per-channel mixture gate) or a GQA attention layer. Most layers are
cheap local convolutions; 3 sliding-window GQA layers (window 128) and one
final global GQA layer provide explicit token-to-token interaction.

Expected trade-off: no recurrent state, so long-range memory must pass
through attention every few layers; in exchange the dual-scale convolution
gives both 3-token and 7-token local filters at the same cost class as C
and with no Python time-step loop. Hypothesis is disproved if G fails to
match C/F validation loss at equal steps and tokens while being faster, or
if removing the dual-scale gate does not change results.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from architectures.common.attention import GQAAttention
from architectures.common.convolution import CausalDepthwiseConv1d
from architectures.common.feedforward import make_ffn
from architectures.common.hybrid import HybridCausalLM, _AttentionFFNBlock
from architectures.common.normalization import RMSNorm
from core.config.base import ModelConfig

DEFAULT_LAYER_SCHEDULE = [
    "conv", "conv", "sliding_attention", "conv", "conv", "sliding_attention",
    "conv", "conv", "sliding_attention", "conv", "conv", "full_attention",
]


class GatedDualScaleConvCore(nn.Module):
    """Parallel dual-scale causal convolution with learned per-channel mix.

    h_small = DWConv_k3(x), h_large = DWConv_k7(x)
    mix     = sigmoid(W_mix x)
    y       = mix * h_small + (1 - mix) * h_large
    out     = W_out( y * SiLU(W_in x) )
    """

    def __init__(self, d_model: int, kernel_small: int = 3, kernel_large: int = 7,
                 conv_bias: bool = False):
        super().__init__()
        self.d_model = d_model
        self.kernel_small = kernel_small
        self.kernel_large = kernel_large
        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        self.mix_proj = nn.Linear(d_model, d_model, bias=False)
        self.conv_small = CausalDepthwiseConv1d(d_model, kernel_small, bias=conv_bias)
        self.conv_large = CausalDepthwiseConv1d(d_model, kernel_large, bias=conv_bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_small = self.conv_small(x)
        h_large = self.conv_large(x)
        mix = torch.sigmoid(self.mix_proj(x))
        y = mix * h_small + (1.0 - mix) * h_large
        y = y * F.silu(self.in_proj(x))
        return self.out_proj(y)


class SlidingGQACore(GQAAttention):
    """GQA attention restricted to a local causal window."""


class GlobalGQACore(GQAAttention):
    """Full causal GQA attention."""


class _ConvFFNBlock(nn.Module):
    """Pre-norm residual block: dual-scale convolution + SwiGLU feed-forward."""

    def __init__(self, core: nn.Module, norm: nn.Module, ffn: nn.Module,
                 norm2: nn.Module, dropout: float):
        super().__init__()
        self.norm = norm
        self.core = core
        self.dropout = nn.Dropout(dropout)
        self.norm2 = norm2
        self.ffn = ffn
        self.dropout2 = nn.Dropout(dropout)
        self.block_kind = "conv"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.core(self.norm(x)))
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


class GatedConvHybridModel(HybridCausalLM):
    """Eight dual-scale gated conv + three sliding + one global GQA."""

    def build_layers(self, config: ModelConfig) -> nn.ModuleList:
        schedule = list(config.layer_schedule or DEFAULT_LAYER_SCHEDULE)
        layers = []
        for op in schedule:
            if op == "conv":
                layers.append(self._dual_scale_conv_block(config))
            elif op in ("sliding_attention", "gqa_window"):
                layers.append(self._attention_block(config, sliding=True))
            elif op in ("full_attention", "gqa_global", "gqa"):
                layers.append(self._attention_block(config, sliding=False))
            else:
                raise ValueError(f"Unsupported layer_schedule operator for Model G: {op!r}")
        return nn.ModuleList(layers)

    def _dual_scale_conv_block(self, config: ModelConfig) -> nn.Module:
        core = GatedDualScaleConvCore(
            d_model=config.d_model,
            kernel_small=min(3, config.conv_kernel),
            kernel_large=config.conv_kernel,
            conv_bias=config.conv_bias,
        )
        return _ConvFFNBlock(
            core,
            RMSNorm(config.d_model, eps=config.rms_norm_epsilon),
            make_ffn(config, config.dropout),
            RMSNorm(config.d_model, eps=config.rms_norm_epsilon),
            config.dropout,
        )

    def _attention_block(self, config: ModelConfig, sliding: bool) -> nn.Module:
        cls = SlidingGQACore if sliding else GlobalGQACore
        attn = cls(
            d_model=config.d_model,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            dropout=config.dropout,
            rope_theta=config.rope_theta,
            window_size=config.sliding_window if sliding else 0,
            n_positions=config.context_length,
        )
        return _AttentionFFNBlock(
            attn,
            RMSNorm(config.d_model, eps=config.rms_norm_epsilon),
            make_ffn(config, config.dropout),
            RMSNorm(config.d_model, eps=config.rms_norm_epsilon),
            config.dropout,
            kind="gqa",
        )

    def expected_layer_composition(self, config: ModelConfig) -> dict[str, int]:
        schedule = list(config.layer_schedule or DEFAULT_LAYER_SCHEDULE)
        conv = sum(op == "conv" for op in schedule)
        gqa = sum(
            op in ("sliding_attention", "gqa_window", "full_attention", "gqa_global", "gqa")
            for op in schedule
        )
        return {"conv": conv, "gqa": gqa}
