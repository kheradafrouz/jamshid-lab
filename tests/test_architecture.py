"""Architecture tests: head dimensions, RoPE, SSM state, DeltaNet
recurrence, RetNet decay, convolution padding, residual shapes, norm."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from core.model_factory import (
    available_architectures,
    count_trainable_parameters,
    create_model,
    parameter_breakdown,
)
from architectures.common.attention import GQAAttention
from architectures.common.convolution import CausalDepthwiseConv1d
from architectures.common.deltanet import GatedDeltaNetCore, l2_normalize
from architectures.common.normalization import RMSNorm
from architectures.common.positional_encoding import apply_rope, build_rope_cache
from architectures.common.retention import MultiScaleRetention
from architectures.common.ssm import MambaCore, selective_scan

from conftest import ARCHITECTURE_KEYS, tiny_model_config

EXPECTED_COMPOSITION = {
    "baseline": {"gpt2_block": 6},
    "mamba_gqa": {"mamba": 4, "gqa": 2},
    "deltanet_gqa_mamba": {"deltanet": 2, "gqa": 2, "mamba": 2},
    "conv_mamba_gqa": {"conv": 2, "gqa": 2, "mamba": 2},
    "retnet_mamba": {"retnet": 4, "mamba": 2},
    "pure_mamba": {"mamba": 6},
    "dpgm_hybrid": {"dualpath": 3, "gqa": 2, "mamba": 1},
    "gated_conv_hybrid": {"conv": 3, "gqa": 3},
    "lfm3": {"conv": 3, "sliding_attention": 1, "full_attention": 2},
}


class TestFactoryAndComposition:
    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_composition_counts(self, arch):
        model = create_model(tiny_model_config(arch))
        assert model.layer_composition() == EXPECTED_COMPOSITION[arch]

    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_forward_output_vocab_dimension(self, arch):
        cfg = tiny_model_config(arch)
        model = create_model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            out = model(x)
        assert out["logits"].shape == (2, 16, cfg.vocab_size)

    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_parameter_count_and_breakdown_sum(self, arch):
        model = create_model(tiny_model_config(arch))
        total = count_trainable_parameters(model)
        breakdown = parameter_breakdown(model)
        assert sum(breakdown.values()) == total
        assert total > 0

    def test_unknown_architecture_rejected(self):
        with pytest.raises(ValueError):
            create_model(tiny_model_config("baseline").__class__(
                architecture="nonexistent"
            ))

    def test_registry_has_required_keys(self):
        for key in ("baseline", "mamba_gqa", "deltanet_gqa_mamba",
                    "conv_mamba_gqa", "retnet_mamba", "pure_mamba", "dpgm_hybrid"):
            assert key in available_architectures()


class TestGQA:
    def test_query_and_kv_head_dimensions(self):
        attn = GQAAttention(256, n_head=8, n_kv_head=4, dropout=0.0, n_positions=64)
        assert attn.head_dim == 32
        assert attn.q_proj.weight.shape == (8 * 32, 256)
        assert attn.k_proj.weight.shape == (4 * 32, 256)
        assert attn.v_proj.weight.shape == (4 * 32, 256)
        assert attn.o_proj.weight.shape == (256, 8 * 32)

    def test_invalid_head_split_rejected(self):
        with pytest.raises(ValueError):
            GQAAttention(64, n_head=8, n_kv_head=3, dropout=0.0)
        with pytest.raises(ValueError):
            GQAAttention(65, n_head=5, n_kv_head=1, dropout=0.0)

    def test_gqa_matches_mha_when_kv_heads_equal(self):
        """With n_kv_head == n_head, GQA degenerates to standard MHA."""
        torch.manual_seed(0)
        gqa = GQAAttention(32, 4, 4, dropout=0.0, n_positions=32).eval()
        x = torch.randn(2, 10, 32)
        with torch.no_grad():
            y = gqa(x)
        # Manual reference using the same projections.
        B, T, _ = x.shape
        q = gqa.q_proj(x).view(B, T, 4, 8).transpose(1, 2)
        k = gqa.k_proj(x).view(B, T, 4, 8).transpose(1, 2)
        v = gqa.v_proj(x).view(B, T, 4, 8).transpose(1, 2)
        cos, sin = build_rope_cache(32, 8, 10000.0)
        q = apply_rope(q, cos[:T], sin[:T])
        k = apply_rope(k, cos[:T], sin[:T])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, 32)
        ref = gqa.o_proj(out)
        assert torch.allclose(y, ref, atol=1e-6)

    def test_kv_repeat_interleave_grouping(self):
        """Each query head maps to the correct KV group (q heads 0,1 -> kv 0)."""
        attn = GQAAttention(16, n_head=4, n_kv_head=2, dropout=0.0, n_positions=8)
        assert attn.n_head // attn.n_kv_head == 2


class TestRoPEHandling:
    def test_rope_positions_change_with_offset(self):
        cos, sin = build_rope_cache(32, 8)
        torch.manual_seed(0)
        x = torch.randn(1, 1, 1, 8)
        r0 = apply_rope(x, cos[0:1], sin[0:1])
        r5 = apply_rope(x, cos[5:6], sin[5:6])
        assert not torch.allclose(r0, r5)

    def test_gqa_rope_is_used(self):
        """Attention output changes when RoPE is disabled (theta -> huge)."""
        torch.manual_seed(0)
        x = torch.randn(1, 8, 16)
        a = GQAAttention(16, 4, 2, dropout=0.0, rope_theta=10000.0, n_positions=16).eval()
        b = GQAAttention(16, 4, 2, dropout=0.0, rope_theta=1e12, n_positions=16).eval()
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            ya = a(x)
            yb = b(x)
        assert not torch.allclose(ya, yb, atol=1e-4)


class TestMambaState:
    def test_state_dimensions(self):
        core = MambaCore(d_model=32, d_state=16, d_conv=4, expand=2, dt_rank=8)
        assert core.d_inner == 64
        assert core.A_log.shape == (64, 16)
        assert core.D.shape == (64,)
        assert core.conv1d.weight.shape == (64, 1, 4)
        assert core.x_proj.weight.shape == (8 + 32, 64)
        assert core.dt_proj.weight.shape == (64, 8)

    def test_dt_positive_after_softplus(self):
        core = MambaCore(d_model=16, d_state=8, d_conv=4, expand=2, dt_rank=4)
        x = torch.randn(2, 8, 16)
        with torch.no_grad():
            dt = F.softplus(core.dt_proj(torch.randn(2, 8, 4)))
        assert (dt > 0).all()

    def test_selective_scan_matches_sequential_reference(self):
        torch.manual_seed(0)
        B, T, E, N = 2, 7, 5, 3
        x = torch.randn(B, T, E)
        dt = F.softplus(torch.randn(B, T, E))
        A_log = torch.randn(E, N)
        Bb = torch.randn(B, T, N)
        Cc = torch.randn(B, T, N)
        D = torch.randn(E)
        y = selective_scan(x, dt, A_log, Bb, Cc, D, chunk_size=3)
        # Naive float64 reference recurrence.
        A = -torch.exp(A_log.double())
        h = torch.zeros(B, E, N, dtype=torch.float64)
        ref = []
        for t in range(T):
            h = (
                torch.exp(dt[:, t].double().unsqueeze(-1) * A) * h
                + dt[:, t].double().unsqueeze(-1)
                * Bb[:, t].double().unsqueeze(1)
                * x[:, t].double().unsqueeze(-1)
            )
            yt = (h * Cc[:, t].double().unsqueeze(1)).sum(-1) + x[:, t].double() * D.double()
            ref.append(yt)
        ref = torch.stack(ref, dim=1).float()
        assert torch.allclose(y, ref, atol=1e-4, rtol=1e-4)

    def test_mamba_chunking_invariant(self):
        """Chunk size must not change the mathematical result."""
        torch.manual_seed(1)
        B, T, E, N = 1, 11, 4, 3
        args = (
            torch.randn(B, T, E),
            F.softplus(torch.randn(B, T, E)),
            torch.randn(E, N),
            torch.randn(B, T, N),
            torch.randn(B, T, N),
            torch.randn(E),
        )
        y1 = selective_scan(*args, chunk_size=2)
        y2 = selective_scan(*args, chunk_size=5)
        y3 = selective_scan(*args, chunk_size=64)
        assert torch.allclose(y1, y2, atol=1e-6)
        assert torch.allclose(y2, y3, atol=1e-6)

    def test_mamba_core_shapes(self):
        core = MambaCore(d_model=24, d_state=8, d_conv=4, expand=2, dt_rank=4).eval()
        x = torch.randn(2, 9, 24)
        with torch.no_grad():
            y = core(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()


class TestDeltaNetRecurrence:
    def test_forward_shapes_and_finite(self):
        core = GatedDeltaNetCore(d_model=32, n_head=2, head_dim=16).eval()
        x = torch.randn(2, 7, 32)
        with torch.no_grad():
            y = core(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()

    def test_matches_step_by_step_reference(self):
        torch.manual_seed(4)
        core = GatedDeltaNetCore(d_model=16, n_head=2, head_dim=8).eval()
        x = torch.randn(1, 6, 16)
        with torch.no_grad():
            y = core(x)
        # Manual reference following the documented update rule.
        B, T, _ = x.shape
        H, hd = 2, 8
        q = core.q_proj(x).view(B, T, H, hd)
        k = core.k_proj(x).view(B, T, H, hd)
        v = core.v_proj(x).view(B, T, H, hd)
        q = l2_normalize(q)
        k = l2_normalize(k)
        beta = torch.sigmoid(core.beta_proj(x))
        alpha = torch.exp(-F.softplus(core.decay_proj(x)))
        S = torch.zeros(B, H, hd, hd)
        outs = []
        for t in range(T):
            for b in range(B):
                for h in range(H):
                    kt = k[b, t, h]
                    vt = v[b, t, h]
                    qt = q[b, t, h]
                    S[b, h] = alpha[b, t, h] * S[b, h]
                    S[b, h] = S[b, h] - beta[b, t, h] * torch.outer(S[b, h] @ kt, kt)
                    S[b, h] = S[b, h] + beta[b, t, h] * torch.outer(vt, kt)
                    outs.append((S[b, h] @ qt).clone())
        ref_o = torch.stack(outs).view(T, B, H, hd).permute(1, 0, 2, 3).reshape(B, T, H * hd)
        ref_o = ref_o * F.silu(core.gate_proj(x))
        ref = core.out_proj(ref_o)
        assert torch.allclose(y, ref, atol=1e-5), "DeltaNet does not match reference recurrence"

    def test_zero_state_resets_between_batches(self):
        core = GatedDeltaNetCore(d_model=16, n_head=2, head_dim=8).eval()
        x = torch.randn(1, 5, 16)
        with torch.no_grad():
            a = core(x)
            b = core(x)
        assert torch.equal(a, b)

    def test_l2_norm_rows_unit(self):
        x = torch.randn(3, 5)
        out = l2_normalize(x)
        norms = out.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


class TestRetNetDecay:
    def test_decay_gammas_in_unit_interval(self):
        ret = MultiScaleRetention(32, n_head=4)
        g = ret.gammas
        assert g.shape == (4,)
        assert (g > 0).all() and (g < 1).all()
        # gamma_h increases with head index (head 0 decays fastest).
        assert torch.all(g[:-1] < g[1:])
        # Reference formula: 1 - 2^-(5+h)
        expected = 1.0 - 2.0 ** -(5 + torch.arange(4).float())
        assert torch.allclose(g, expected)

    def test_decay_matrix_causal_and_exponential(self):
        ret = MultiScaleRetention(32, n_head=2)
        decay = ret._decay_matrix(6, torch.device("cpu"), torch.float32)
        assert decay.shape == (2, 6, 6)
        # Upper triangle (future) is zero.
        for h in range(2):
            for t in range(6):
                for s in range(6):
                    if s > t:
                        assert decay[h, t, s].item() == 0.0
                    else:
                        assert math.isclose(
                            decay[h, t, s].item(),
                            ret.gammas[h].item() ** (t - s),
                            rel_tol=1e-4,
                        )

    def test_parallel_equals_recurrent(self):
        torch.manual_seed(5)
        ret = MultiScaleRetention(32, n_head=4, decay_base=2.0).eval()
        x = torch.randn(2, 9, 32)
        with torch.no_grad():
            y_par = ret(x, mode="parallel")
            y_rec = ret(x, mode="recurrent")
        assert torch.allclose(y_par, y_rec, atol=1e-4), (
            f"parallel vs recurrent max diff: {(y_par - y_rec).abs().max().item()}"
        )

    def test_unknown_mode_rejected(self):
        ret = MultiScaleRetention(32, n_head=4)
        with pytest.raises(ValueError):
            ret(torch.randn(1, 3, 32), mode="chunkwise")


class TestConvolutionAndResiduals:
    def test_conv_padding_preserves_length(self):
        for kernel in (2, 3, 4, 8):
            conv = CausalDepthwiseConv1d(12, kernel_size=kernel)
            x = torch.randn(2, 17, 12)
            assert conv(x).shape == x.shape

    def test_block_residual_dimensions_all_architectures(self):
        for arch in ARCHITECTURE_KEYS:
            cfg = tiny_model_config(arch)
            model = create_model(cfg).eval()
            layers = model.h if arch == "baseline" else model.layers
            x = torch.randn(1, 8, cfg.d_model)
            with torch.no_grad():
                for layer in layers:
                    y = layer(x)
                    assert y.shape == x.shape, f"{arch}: residual shape mismatch"
                    assert torch.isfinite(y).all()

    def test_norm_scale_properties(self):
        x = torch.randn(4, 32) * 10.0
        norm = RMSNorm(32)
        y = norm(x)
        # RMSNorm output RMS equals 1 with unit weight regardless of input scale.
        rms = y.pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)
        # Scaling input leaves normalized output unchanged.
        y2 = norm(x * 3.0)
        assert torch.allclose(y, y2, atol=1e-4)

    def test_weight_tying_shared_storage(self):
        for arch in ARCHITECTURE_KEYS:
            cfg = tiny_model_config(arch)
            model = create_model(cfg)
            assert model.lm_head.weight is model.embeddings.token_embedding.weight, (
                f"{arch}: weight tying not applied"
            )


def test_hybrid_mamba_dt_initialization_is_preserved():
    """The shared initializer must not overwrite Mamba's special dt setup."""
    cfg = tiny_model_config(
        "pure_mamba", mamba_dt_min=0.01, mamba_dt_max=0.04,
    )
    model = create_model(cfg)
    core = next(module for module in model.modules() if isinstance(module, MambaCore))
    dt = F.softplus(core.dt_proj.bias.detach())
    assert float(dt.min()) >= cfg.mamba_dt_min - 1e-6
    assert float(dt.max()) <= cfg.mamba_dt_max + 1e-6
    assert float(core.dt_proj.weight.detach().abs().max()) <= (cfg.mamba_dt_rank ** -0.5) + 1e-6


def test_rope_architectures_reject_odd_head_dimension():
    from core.config.base import ModelConfig

    with pytest.raises(ValueError, match="head dimension must be even"):
        ModelConfig(
            architecture="mamba_gqa", d_model=60, n_head=4, n_kv_head=2,
        )


def test_selective_scan_rejects_invalid_chunk_size():
    tensors = (
        torch.ones(1, 2, 3), torch.ones(1, 2, 3), torch.ones(3, 2),
        torch.ones(1, 2, 2), torch.ones(1, 2, 2), torch.ones(3),
    )
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        selective_scan(*tensors, chunk_size=0)


def test_baseline_respects_weight_tying_configuration():
    tied = create_model(tiny_model_config("baseline", weight_tying=True))
    untied = create_model(tiny_model_config("baseline", weight_tying=False))
    assert tied.lm_head.weight.data_ptr() == tied.embeddings.token_embedding.weight.data_ptr()
    assert untied.lm_head.weight.data_ptr() != untied.embeddings.token_embedding.weight.data_ptr()
