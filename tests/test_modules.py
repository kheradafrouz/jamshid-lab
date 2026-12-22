"""Unit tests: normalization, feed-forward, RoPE, convolution."""

from __future__ import annotations

import math

import pytest
import torch

from architectures.common.convolution import CausalDepthwiseConv1d, GatedShortConvBlock
from architectures.common.feedforward import GPT2MLP, SwiGLU, make_ffn
from architectures.common.normalization import RMSNorm, make_norm
from architectures.common.positional_encoding import apply_rope, build_rope_cache


class TestNormalization:
    def test_rmsnorm_output_scale(self):
        norm = RMSNorm(32, eps=1e-6)
        x = torch.randn(4, 10, 32)
        y = norm(x)
        assert y.shape == x.shape
        # RMSNorm output has RMS ~ weight mean scale (weight=1 -> RMS ~ 1)
        rms = y.float().pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)

    def test_rmsnorm_gradient_finite(self):
        norm = RMSNorm(16)
        x = torch.randn(2, 16, requires_grad=True)
        norm(x).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_make_norm_rejects_unknown(self):
        with pytest.raises(ValueError):
            make_norm(8, "powernorm", 1e-5)


class TestFeedForward:
    def test_gpt2_mlp_legacy_gelu_matches_formula(self):
        mlp = GPT2MLP(8, dropout=0.0)
        x = torch.randn(2, 8)
        # Reference: tanh-approx GELU applied to c_fc output.
        h = mlp.c_fc(x)
        ref = 0.5 * h * (1.0 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (h + 0.044715 * torch.pow(h, 3.0))
        ))
        ref = mlp.c_proj(ref)
        assert torch.allclose(mlp(x), ref, atol=1e-6)

    def test_swiglu_shapes_and_zero_dropout(self):
        ffn = SwiGLU(16, 48)
        x = torch.randn(2, 7, 16)
        assert ffn(x).shape == (2, 7, 16)
        n_params = sum(p.numel() for p in ffn.parameters())
        assert n_params == 3 * 16 * 48

    def test_make_ffn_types(self):
        class Cfg:
            d_model = 8
            ffn_type = "gelu"
            ffn_hidden = 32

        assert isinstance(make_ffn(Cfg(), 0.0), GPT2MLP)
        Cfg.ffn_type = "swiglu"
        assert isinstance(make_ffn(Cfg(), 0.0), SwiGLU)
        Cfg.ffn_type = "gelu"
        Cfg.ffn_hidden = 31  # invalid for gelu
        with pytest.raises(ValueError):
            make_ffn(Cfg(), 0.0)


class TestRoPE:
    def test_rope_preserves_norm(self):
        cos, sin = build_rope_cache(16, 8, theta=10000.0)
        x = torch.randn(2, 4, 16, 8)
        y = apply_rope(x, cos, sin)
        assert torch.allclose(
            x.float().norm(dim=-1), y.float().norm(dim=-1), atol=1e-5
        )

    def test_rope_relative_position_property(self):
        # q rotated at position m dot k rotated at position n depends only
        # on (m - n): rotating both by a constant offset keeps inner products
        # between equal-frequency components invariant.
        cos, sin = build_rope_cache(32, 8, theta=10000.0)
        torch.manual_seed(1)
        # Each call rotates one query/key vector at a selected absolute position.
        q = torch.randn(1, 1, 1, 8)
        k = torch.randn(1, 1, 1, 8)
        scores_direct = []
        scores_shifted = []
        for m in range(4, 12):
            qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
            kn = apply_rope(k, cos[m - 3:m - 2], sin[m - 3:m - 2])
            scores_direct.append((qm * kn).sum().item())
        for m in range(8, 16):
            qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
            kn = apply_rope(k, cos[m - 3:m - 2], sin[m - 3:m - 2])
            scores_shifted.append((qm * kn).sum().item())
        assert torch.allclose(
            torch.tensor(scores_direct), torch.tensor(scores_shifted), atol=1e-4
        )

    def test_rope_rejects_mismatch(self):
        cos, sin = build_rope_cache(8, 8)
        with pytest.raises(ValueError):
            apply_rope(torch.randn(1, 1, 4, 8), cos, sin)


class TestCausalConvolution:
    def test_depthwise_conv_strict_causality(self):
        conv = CausalDepthwiseConv1d(channels=4, kernel_size=3)
        conv.eval()
        x = torch.randn(1, 10, 4)
        with torch.no_grad():
            y_full = conv(x)
            y_prefix = conv(x[:, :6, :])
        assert torch.allclose(y_full[:, :6, :], y_prefix, atol=1e-6), (
            "conv output at position t must not depend on inputs > t"
        )

    def test_depthwise_conv_matches_manual_reference(self):
        conv = CausalDepthwiseConv1d(channels=3, kernel_size=4)
        conv.eval()
        x = torch.randn(1, 9, 3)
        with torch.no_grad():
            y = conv(x)
            weight = conv.conv.weight.squeeze(1)  # [C, K]
            bias = conv.conv.bias
            ref = torch.zeros_like(y)
            for t in range(9):
                for c in range(3):
                    acc = bias[c].item()
                    for k in range(4):
                        src = t - 3 + k
                        if src >= 0:
                            acc += weight[c, k].item() * x[0, src, c].item()
                    ref[0, t, c] = acc
        assert torch.allclose(y, ref, atol=1e-5)

    def test_gated_short_conv_block_residual_ready(self):
        block = GatedShortConvBlock(d_model=16, kernel_size=4, dropout=0.0)
        x = torch.randn(2, 12, 16)
        y = block(x)
        assert y.shape == x.shape
        y.sum().backward()
        assert all(p.grad is not None for p in block.parameters())
