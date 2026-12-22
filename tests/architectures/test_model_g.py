"""Tests for Model G: gated dual-scale convolution-attention hybrid."""

from __future__ import annotations

import torch
import pytest

from architectures.architecture_g.model import (
    DEFAULT_LAYER_SCHEDULE,
    GatedConvHybridModel,
    GatedDualScaleConvCore,
)
from core.config import ModelConfig, load_model_config_by_id
from core.model_factory import count_parameters, create_model


def tiny_g(**overrides) -> ModelConfig:
    base = dict(
        architecture="gated_conv_hybrid",
        vocab_size=96,
        context_length=64,
        d_model=32,
        n_layer=4,
        layer_schedule=["conv", "conv", "sliding_attention", "full_attention"],
        n_head=4,
        n_kv_head=2,
        rope_theta=10000.0,
        sliding_window=8,
        conv_kernel=7,
        conv_bias=False,
        ffn_type="swiglu",
        ffn_hidden=48,
        norm_type="rmsnorm",
        dropout=0.0,
        max_parameters=12_000_000,
        gqa_layers=[],
        mamba_layers=[],
        conv_layers=[],
        dualpath_layers=[],
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_model_g_config_builds_within_budget():
    config = load_model_config_by_id("model_g")
    model = create_model(config)
    assert isinstance(model, GatedConvHybridModel)
    assert model.layer_composition() == {"conv": 8, "gqa": 4}
    assert count_parameters(model) <= 12_000_000
    assert config.layer_schedule == DEFAULT_LAYER_SCHEDULE


def test_g_schedule_matches_intended_attention_placement():
    config = load_model_config_by_id("model_g")
    schedule = config.layer_schedule
    assert schedule.count("conv") == 8
    assert schedule.count("sliding_attention") == 3
    assert schedule.count("full_attention") == 1
    assert schedule[-1] == "full_attention"


def test_dual_scale_conv_formula_matches_reference():
    torch.manual_seed(0)
    core = GatedDualScaleConvCore(16, kernel_small=3, kernel_large=7, conv_bias=False).eval()
    x = torch.randn(2, 11, 16)
    with torch.no_grad():
        y = core(x)
        h3 = core.conv_small(x)
        h7 = core.conv_large(x)
        mix = torch.sigmoid(core.mix_proj(x))
        ref = core.out_proj((mix * h3 + (1 - mix) * h7) * torch.nn.functional.silu(core.in_proj(x)))
    assert torch.allclose(y, ref, atol=1e-6)


def test_dual_scale_conv_is_causal():
    torch.manual_seed(1)
    core = GatedDualScaleConvCore(8, kernel_small=3, kernel_large=7, conv_bias=False).eval()
    x = torch.randn(1, 12, 8)
    with torch.no_grad():
        base = core(x)
        changed = x.clone()
        changed[:, 7:] += 5.0
        out = core(changed)
    assert torch.allclose(base[:, :7], out[:, :7], atol=1e-6)
    assert not torch.allclose(base[:, 7:], out[:, 7:], atol=1e-3)


def test_sliding_attention_does_not_leak_future_or_past_beyond_window():
    torch.manual_seed(2)
    model = create_model(tiny_g()).eval()
    attn_block = model.layers[2]
    x = torch.randn(1, 16, 32)
    with torch.no_grad():
        base = attn_block(x)
        future = x.clone()
        future[:, 10:] += 3.0
        out_future = attn_block(future)
    assert torch.allclose(base[:, :10], out_future[:, :10], atol=1e-5)

    # A token outside the sliding window (more than window=8 behind) must not
    # influence the final query in the attention operator itself.
    attn = attn_block.attn
    with torch.no_grad():
        base_attn = attn(x)
        past = x.clone()
        past[:, 0:2] += 4.0
        out_past = attn(past)
    # Query position 15 with window 8 cannot see positions 0..1.
    assert torch.allclose(base_attn[:, 15], out_past[:, 15], atol=1e-5)


def test_global_attention_uses_full_context():
    torch.manual_seed(3)
    model = create_model(tiny_g()).eval()
    attn = model.layers[3].attn
    x = torch.randn(1, 16, 32)
    with torch.no_grad():
        base = attn(x)
        past = x.clone()
        past[:, 0] += 4.0
        out = attn(past)
    assert not torch.allclose(base[:, 15], out[:, 15], atol=1e-4)


def test_full_model_is_causal_and_backward_is_finite():
    torch.manual_seed(4)
    model = create_model(tiny_g())
    x = torch.randint(0, 96, (2, 20))
    out = model(x)
    assert out["logits"].shape == (2, 20, 96)
    loss = torch.nn.functional.cross_entropy(
        out["logits"][:, :-1].reshape(-1, 96), x[:, 1:].reshape(-1)
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    model.eval()
    with torch.no_grad():
        a = model(x)["logits"]
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 1) % 96
        b = model(x2)["logits"]
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5)


def test_weight_tying_and_mode_restoration():
    from evaluation import generate_text

    class StubTokenizer:
        vocab_size = 96
        eos_id = 95

        def encode(self, text):
            return [1, 2, 3]

        def decode(self, ids):
            return " ".join(map(str, ids))

    model = create_model(tiny_g()).eval()
    assert model.lm_head.weight is model.embeddings.token_embedding.weight
    model.train()
    result = generate_text(
        model, StubTokenizer(), prompt="x", max_new_tokens=3, temperature=0.0,
        device=torch.device("cpu"), context_length=64, eos_id=None,
    )
    assert result["generated_token_count"] == 3
    assert model.training is True


def test_g_parameter_budget_rejected_when_too_small():
    config = tiny_g(max_parameters=100)
    with pytest.raises(ValueError):
        create_model(config)
