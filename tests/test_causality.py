"""Causality tests: future tokens must never influence earlier outputs.

Verified end-to-end for every architecture (random perturbation of the
inputs after position k must leave logits at positions <= k unchanged), plus
direct unit checks of causal convolution, causal attention masks, recurrent
state updates and step-by-step autoregressive generation consistency.
"""

from __future__ import annotations

import pytest
import torch

from core.model_factory import create_model
from architectures.common.attention import GQAAttention
from architectures.common.convolution import CausalDepthwiseConv1d

from conftest import ARCHITECTURE_KEYS, tiny_model_config


def _tiny(arch, **overrides):
    return tiny_model_config(arch, **overrides)


class TestEndToEndCausality:
    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_future_tokens_do_not_affect_past_logits(self, arch):
        torch.manual_seed(11)
        cfg = _tiny(arch)
        model = create_model(cfg).eval()
        vocab = cfg.vocab_size
        seq = 24
        x = torch.randint(0, vocab, (2, seq))
        k = 10  # perturb positions > k

        with torch.no_grad():
            base = model(x)["logits"]

        x_mod = x.clone()
        x_mod[:, k + 1:] = (x_mod[:, k + 1:] + 7) % vocab
        with torch.no_grad():
            modified = model(x_mod)["logits"]

        assert torch.allclose(base[:, : k + 1], modified[:, : k + 1], atol=1e-5), (
            f"{arch}: future tokens changed earlier logits"
        )
        # Sanity: the perturbation must actually matter somewhere later.
        assert not torch.allclose(base[:, k + 1:], modified[:, k + 1:], atol=1e-4)

    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_changing_prefix_never_changes_future_from_nothing(self, arch):
        """Changing tokens at the *end* cannot affect any earlier position,
        and changing token 0 is allowed to affect everything after it."""
        torch.manual_seed(12)
        cfg = _tiny(arch)
        model = create_model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 16))
        with torch.no_grad():
            base = model(x)["logits"]
        x2 = x.clone()
        x2[:, 0] = (x2[:, 0] + 3) % cfg.vocab_size
        with torch.no_grad():
            out2 = model(x2)["logits"]
        # Position 0 is unchanged (depends only on token 0..0 which is same
        # input position? No: token 0 changed, so position 0 may change.
        # Position 1..15 may change. Position <0 none. Instead check the
        # reverse: modifying token 15 changes only position 15.
        x3 = x.clone()
        x3[:, 15] = (x3[:, 15] + 3) % cfg.vocab_size
        with torch.no_grad():
            out3 = model(x3)["logits"]
        assert torch.allclose(base[:, :15], out3[:, :15], atol=1e-5)
        assert not torch.allclose(base[:, 15], out3[:, 15], atol=1e-5)

    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_autoregressive_prefix_consistency(self, arch):
        """Logits for a prefix computed inside a longer sequence equal the
        logits computed from the prefix alone (causal consistency)."""
        torch.manual_seed(13)
        cfg = _tiny(arch)
        model = create_model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 20))
        with torch.no_grad():
            full = model(x)["logits"]
            prefix = model(x[:, :12])["logits"]
        assert torch.allclose(full[:, :12], prefix, atol=1e-5), (
            f"{arch}: prefix logits differ when computed alone vs in context"
        )


class TestCausalComponents:
    def test_gqa_attention_is_causal(self):
        torch.manual_seed(0)
        attn = GQAAttention(32, 4, 2, dropout=0.0, window_size=0, n_positions=64).eval()
        x = torch.randn(1, 16, 32)
        with torch.no_grad():
            y = attn(x)
        x2 = x.clone()
        x2[:, 8:] = torch.randn_like(x2[:, 8:])
        with torch.no_grad():
            y2 = attn(x2)
        assert torch.allclose(y[:, :8], y2[:, :8], atol=1e-6)
        assert not torch.allclose(y[:, 8:], y2[:, 8:], atol=1e-4)

    def test_gqa_sliding_window_blocks_far_past(self):
        torch.manual_seed(0)
        attn = GQAAttention(32, 4, 2, dropout=0.0, window_size=4, n_positions=64).eval()
        x = torch.randn(1, 16, 32)
        with torch.no_grad():
            y = attn(x)
        x2 = x.clone()
        x2[:, 0] = x2[:, 0] + 5.0  # position 0 outside window of positions >= 5
        with torch.no_grad():
            y2 = attn(x2)
        # positions 4..15 have window [max(0,t-3)..t]; position 0 is in window
        # for t <= 3 only.
        assert torch.allclose(y[:, 4:], y2[:, 4:], atol=1e-5)

    def test_causal_conv_window(self):
        conv = CausalDepthwiseConv1d(8, kernel_size=4).eval()
        x = torch.randn(1, 12, 8)
        with torch.no_grad():
            y = conv(x)
        x2 = x.clone()
        x2[:, 5:] = torch.randn_like(x2[:, 5:])
        with torch.no_grad():
            y2 = conv(x2)
        assert torch.allclose(y[:, :5], y2[:, :5], atol=1e-6)

    def test_recurrent_state_determinism(self):
        """Mamba / DeltaNet blocks are deterministic functions of the input
        (state re-initialized at zero per sequence)."""
        torch.manual_seed(2)
        for arch in ("pure_mamba", "deltanet_gqa_mamba"):
            cfg = _tiny(arch)
            model = create_model(cfg).eval()
            x = torch.randint(0, cfg.vocab_size, (1, 12))
            with torch.no_grad():
                a = model(x)["logits"]
                b = model(x)["logits"]
            assert torch.equal(a, b), f"{arch} not deterministic in eval"
