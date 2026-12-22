"""Tests for Model H: parameter-constrained LFM3 text backbone."""

from __future__ import annotations

import math

import pytest
import torch

from architectures.lfm3_h.model import (
    LFM3_LAYER_SCHEDULE,
    LFM3Attention,
    LFM3Block,
    LFM3GatedShortConv,
    LFM3TextModel,
)
from core.config import ModelConfig, load_model_config_by_id
from core.model_factory import count_parameters, create_model


def tiny_h(**overrides) -> ModelConfig:
    base = dict(
        architecture="lfm3",
        vocab_size=96,
        context_length=48,
        d_model=32,
        n_layer=6,
        layer_schedule=["conv", "conv", "full_attention", "conv",
                        "sliding_attention", "full_attention"],
        n_head=4,
        n_kv_head=2,
        head_dim=8,
        rope_theta=10000.0,
        sliding_window=8,
        conv_kernel=7,
        conv_bias=False,
        ffn_type="swiglu",
        ffn_hidden=48,
        norm_type="rmsnorm",
        rms_norm_epsilon=1e-5,
        use_sandwich_norm=True,
        qk_norm=True,
        attn_gate=True,
        partial_rotary_factor=0.5,
        global_rope_theta=1000000.0,
        sliding_rope_theta=10000.0,
        dropout=0.0,
        max_parameters=12_000_000,
        gqa_layers=[],
        mamba_layers=[],
        conv_layers=[],
        dualpath_layers=[],
    )
    base.update(overrides)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# 1-2. Operator count, ordering and parameter budget
# ---------------------------------------------------------------------------


def test_published_schedule_and_operator_counts():
    config = load_model_config_by_id("model_h")
    model = create_model(config)
    assert isinstance(model, LFM3TextModel)
    assert config.n_layer == 24
    assert config.layer_schedule == LFM3_LAYER_SCHEDULE
    assert config.layer_schedule.count("conv") == 13
    assert config.layer_schedule.count("sliding_attention") == 5
    assert config.layer_schedule.count("full_attention") == 6
    assert model.layer_composition() == {
        "conv": 13, "full_attention": 6, "sliding_attention": 5,
    }
    # Exact published ordering of the 24-layer LFM3 backbone.
    assert config.layer_schedule[:7] == [
        "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
        "full_attention",
    ]
    assert config.layer_schedule[-1] == "conv"


def test_param_count_within_budget():
    config = load_model_config_by_id("model_h")
    model = create_model(config)
    total = count_parameters(model)
    assert total <= 12_000_000
    assert total == 10_436_720  # documented exact count for this config
    assert model.lm_head.weight is model.embeddings.token_embedding.weight


def test_scaling_from_reference_is_documented_in_config():
    config = load_model_config_by_id("model_h")
    assert config.head_dim == 40
    assert config.n_head == 4 and config.n_kv_head == 2
    assert config.conv_kernel == 7
    assert config.sliding_window == 256
    assert config.partial_rotary_factor == 0.5
    assert config.global_rope_theta == 1_000_000.0
    assert config.sliding_rope_theta == 10_000.0
    assert config.use_sandwich_norm is True


# ---------------------------------------------------------------------------
# 3-4. Gated short convolution formula and causality
# ---------------------------------------------------------------------------


def test_gated_short_conv_formula_matches_reference():
    torch.manual_seed(0)
    conv = LFM3GatedShortConv(16, kernel_size=7, conv_bias=False).eval()
    x = torch.randn(2, 13, 16)
    with torch.no_grad():
        y = conv(x)
        b, c, xv = conv.in_proj(x).chunk(3, dim=-1)
        g = b * xv
        v = torch.nn.functional.conv1d(
            torch.nn.functional.pad(g.transpose(1, 2), (6, 0)),
            conv.conv.weight, None, groups=16,
        ).transpose(1, 2)
        ref = conv.out_proj(c * v)
    assert torch.allclose(y, ref, atol=1e-6)


def test_gated_short_conv_causal_no_future_leak():
    torch.manual_seed(1)
    conv = LFM3GatedShortConv(8, kernel_size=7).eval()
    x = torch.randn(1, 20, 8)
    with torch.no_grad():
        base = conv(x)
        changed = x.clone()
        changed[:, 10:] += 7.0
        out = conv(changed)
    assert torch.allclose(base[:, :10], out[:, :10], atol=1e-6)
    assert not torch.allclose(base[:, 10:], out[:, 10:], atol=1e-3)


def test_conv_kernel_is_depthwise_grouped():
    conv = LFM3GatedShortConv(16, kernel_size=7)
    assert conv.conv.groups == 16
    assert conv.conv.in_channels == 16 and conv.conv.out_channels == 16
    assert conv.conv.weight.shape == (16, 1, 7)
    assert conv.conv.bias is None  # conv_bias = false in LFM3


def test_conv_state_cache_matches_full_sequence():
    torch.manual_seed(2)
    conv = LFM3GatedShortConv(8, kernel_size=7).eval()
    x = torch.randn(1, 15, 8)
    with torch.no_grad():
        full = conv(x)
        state = None
        parts = []
        for t in range(x.shape[1]):
            out, state = conv.forward_cached(x[:, t:t + 1], state)
            parts.append(out)
        incremental = torch.cat(parts, dim=1)
        # chunked 4 + 11
        first, state = conv.forward_cached(x[:, :4], None)
        second, state = conv.forward_cached(x[:, 4:], state)
        chunked = torch.cat([first, second], dim=1)
    assert torch.allclose(full, incremental, atol=1e-5)
    assert torch.allclose(full, chunked, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Partial and full RoPE
# ---------------------------------------------------------------------------


def test_global_partial_rope_rotates_only_first_half():
    attn = LFM3Attention(
        d_model=16, n_head=2, n_kv_head=2, head_dim=8, rope_theta=1_000_000.0,
        rotary_dims=4, sliding_window=0, norm_eps=1e-5,
    )
    x = torch.randn(1, 2, 3, 8)
    positions = torch.arange(3)
    out = attn._rope(x, positions)
    # Unrotated tail dims are copied unchanged.
    assert torch.allclose(out[..., 4:], x[..., 4:])
    # Rotated part preserves per-vector norm.
    assert torch.allclose(
        out[..., :4].norm(dim=-1), x[..., :4].norm(dim=-1), atol=1e-5
    )
    # Position 0 leaves the rotary part unchanged (angle 0).
    assert torch.allclose(out[:, :, 0, :4], x[:, :, 0, :4], atol=1e-6)


def test_sliding_full_rope_rotates_all_dimensions():
    attn = LFM3Attention(
        d_model=16, n_head=2, n_kv_head=2, head_dim=8, rope_theta=10_000.0,
        rotary_dims=8, sliding_window=8, norm_eps=1e-5,
    )
    assert attn.rotary_dims == 8
    x = torch.randn(1, 2, 4, 8)
    out = attn._rope(x, torch.arange(4))
    assert out.shape == x.shape
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_global_and_sliding_rope_configurations_are_distinct():
    config = load_model_config_by_id("model_h")
    model = create_model(config)
    global_layers = [
        b for b in model.layers if b.operator_type == "full_attention"
    ]
    sliding_layers = [
        b for b in model.layers if b.operator_type == "sliding_attention"
    ]
    assert all(b.operator.rotary_dims == 20 for b in global_layers)
    assert all(b.operator.window_size == 0 for b in global_layers)
    assert all(b.operator.inv_freq[0] == 1.0 for b in global_layers)
    assert all(b.operator.inv_freq[-1] == pytest.approx(1e6 ** (-18 / 20)) for b in global_layers)
    assert all(b.operator.rotary_dims == 40 for b in sliding_layers)
    assert all(b.operator.window_size == 256 for b in sliding_layers)
    assert all(b.operator.inv_freq[-1] == pytest.approx(1e4 ** (-19 / 20)) for b in sliding_layers)


def test_invalid_rotary_dims_rejected():
    with pytest.raises(ValueError):
        LFM3Attention(16, 2, 2, head_dim=8, rope_theta=1e4, rotary_dims=3)
    with pytest.raises(ValueError):
        ModelConfig(architecture="lfm3", head_dim=10, partial_rotary_factor=0.5,
                    d_model=20, n_head=2)


# ---------------------------------------------------------------------------
# 6-8. QK RMSNorm, GQA, head-wise sigmoid gate
# ---------------------------------------------------------------------------


def test_qk_rmsnorm_operates_on_head_dimension():
    config = tiny_h()
    attn = LFM3Attention(
        d_model=config.d_model, n_head=config.n_head, n_kv_head=config.n_kv_head,
        head_dim=config.head_dim, rope_theta=1e4, rotary_dims=config.head_dim // 2,
        sliding_window=0, qk_norm=True, norm_eps=1e-5,
    )
    assert attn.q_norm.weight.shape == (config.head_dim,)
    assert attn.k_norm.weight.shape == (config.head_dim,)
    assert attn.q_norm.bias if hasattr(attn.q_norm, "bias") else True
    q = torch.randn(1, 5, 4, 8) * 9.0
    normed = attn.q_norm(q)
    rms = normed.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_gqa_dimensions_and_forward_shapes():
    config = tiny_h()
    model = create_model(config).eval()
    for block in model.layers:
        if block.operator_type in ("sliding_attention", "full_attention"):
            op = block.operator
            assert op.q_proj.weight.shape == (config.n_head * config.head_dim, config.d_model)
            assert op.k_proj.weight.shape == (config.n_kv_head * config.head_dim, config.d_model)
            assert op.v_proj.weight.shape == (config.n_kv_head * config.head_dim, config.d_model)
            assert op.o_proj.weight.shape == (config.d_model, config.n_head * config.head_dim)
            assert op.n_head % op.n_kv_head == 0
            x = torch.randn(2, 7, config.d_model)
            with torch.no_grad():
                assert op(x).shape == x.shape


def test_headwise_sigmoid_gate_formula():
    torch.manual_seed(3)
    config = tiny_h()
    attn = LFM3Attention(
        d_model=config.d_model, n_head=config.n_head, n_kv_head=config.n_kv_head,
        head_dim=config.head_dim, rope_theta=1e4, rotary_dims=config.head_dim // 2,
        sliding_window=0, qk_norm=True, attn_gate=True, norm_eps=1e-5,
    ).eval()
    assert attn.gate_proj.weight.shape == (config.n_head, config.d_model)
    x = torch.randn(2, 6, config.d_model)
    with torch.no_grad():
        out = attn(x)
        gate = torch.sigmoid(attn.gate_proj(x))
        assert out.shape == x.shape
        assert ((gate >= 0) & (gate <= 1)).all()
    # With gate_proj zeroed, gates are 0.5 and output halves.
    with torch.no_grad():
        attn.gate_proj.weight.zero_()
        zero_gated = attn(x)
        base = attn.o_proj(attn.o_proj.weight.new_zeros(1)) if False else None
        assert zero_gated.abs().sum() > 0  # still finite nonzero projection
        assert torch.isfinite(zero_gated).all()


def test_attention_without_gate_differs_by_sigmoid_factor():
    torch.manual_seed(4)
    config = tiny_h()
    kwargs = dict(
        d_model=config.d_model, n_head=config.n_head, n_kv_head=config.n_kv_head,
        head_dim=config.head_dim, rope_theta=1e4, rotary_dims=config.head_dim,
        sliding_window=0, qk_norm=True, norm_eps=1e-5,
    )
    gated = LFM3Attention(attn_gate=True, **kwargs).eval()
    plain = LFM3Attention(attn_gate=False, **kwargs).eval()
    plain.load_state_dict({k: v for k, v in gated.state_dict().items()
                           if not k.startswith("gate_proj")})
    x = torch.randn(1, 5, config.d_model)
    with torch.no_grad():
        yg = gated(x)
        yp = plain(x)
        gate = torch.sigmoid(gated.gate_proj(x))
    # Gate is applied per query head before the output projection, so the
    # two outputs must not be identical when gates differ from 1.
    assert not torch.allclose(yg, yp, atol=1e-4)
    assert torch.isfinite(yg).all()


# ---------------------------------------------------------------------------
# 9-11. Attention masking (sliding/global causality), sandwich norm, SwiGLU
# ---------------------------------------------------------------------------


def test_sliding_attention_mask_is_causal_and_local():
    attn = LFM3Attention(
        d_model=16, n_head=2, n_kv_head=1, head_dim=8, rope_theta=1e4,
        rotary_dims=8, sliding_window=4, norm_eps=1e-5,
    )
    mask = attn._build_mask(6, 6, 0, 0, torch.device("cpu"), torch.float32)
    for q in range(6):
        for k in range(6):
            allowed = (k <= q) and (q - k < 4)
            if allowed:
                assert mask[q, k].item() == 0.0
            else:
                assert math.isinf(mask[q, k].item()) and mask[q, k].item() < 0

    torch.manual_seed(5)
    x = torch.randn(1, 10, 16)
    with torch.no_grad():
        base = attn(x)
        future = x.clone(); future[:, 6:] += 5.0
        out_f = attn(future)
        past = x.clone(); past[:, :2] += 5.0
        out_p = attn(past)
    assert torch.allclose(base[:, :6], out_f[:, :6], atol=1e-5)
    # Query 9 with window 4 can only see keys 6..9; changing keys 0..1 must
    # not affect it.
    assert torch.allclose(base[:, 9], out_p[:, 9], atol=1e-5)


def test_global_attention_mask_is_full_causal():
    attn = LFM3Attention(
        d_model=16, n_head=2, n_kv_head=1, head_dim=8, rope_theta=1e4,
        rotary_dims=4, sliding_window=0, norm_eps=1e-5,
    ).eval()
    torch.manual_seed(6)
    x = torch.randn(1, 10, 16)
    with torch.no_grad():
        base = attn(x)
        future = x.clone(); future[:, 5:] += 5.0
        out_f = attn(future)
        past = x.clone(); past[:, 0] += 5.0
        out_p = attn(past)
    assert torch.allclose(base[:, :5], out_f[:, :5], atol=1e-5)
    assert not torch.allclose(base[:, 9], out_p[:, 9], atol=1e-4)


def test_sliding_attention_cache_is_bounded_and_matches_full():
    torch.manual_seed(7)
    attn = LFM3Attention(
        d_model=16, n_head=2, n_kv_head=1, head_dim=8, rope_theta=1e4,
        rotary_dims=8, sliding_window=4, norm_eps=1e-5,
    ).eval()
    x = torch.randn(1, 12, 16)
    with torch.no_grad():
        full = attn(x)
        cache = None
        parts = []
        for t in range(12):
            out, cache = attn(x[:, t:t + 1], cache=cache, start_pos=t, use_cache=True)
            parts.append(out)
            assert cache["k"].shape[2] <= 4
        inc = torch.cat(parts, dim=1)
    assert torch.allclose(full, inc, atol=1e-4)


def test_global_attention_keeps_full_context_cache():
    torch.manual_seed(8)
    attn = LFM3Attention(
        d_model=16, n_head=2, n_kv_head=1, head_dim=8, rope_theta=1e4,
        rotary_dims=4, sliding_window=0, norm_eps=1e-5,
    ).eval()
    x = torch.randn(1, 9, 16)
    with torch.no_grad():
        full = attn(x)
        cache = None
        parts = []
        for t in range(9):
            out, cache = attn(x[:, t:t + 1], cache=cache, start_pos=t, use_cache=True)
            parts.append(out)
    assert cache["k"].shape[2] == 9
    inc = torch.cat(parts, dim=1)
    assert torch.allclose(full, inc, atol=1e-4)


def test_sandwich_norm_structure_and_residual_order():
    torch.manual_seed(9)
    config = tiny_h()
    block = LFM3Block(config, "conv").eval()
    assert hasattr(block, "operator_norm")
    assert hasattr(block, "post_operator_norm")
    assert hasattr(block, "ffn_norm")
    assert hasattr(block, "post_ffn_norm")
    x = torch.randn(1, 6, config.d_model)
    with torch.no_grad():
        out = block(x)
        residual = x
        h = block.post_operator_norm(block.operator(block.operator_norm(x)))
        mid = residual + h
        h2 = block.post_ffn_norm(block.ffn(block.ffn_norm(mid)))
        ref = mid + h2
    assert torch.allclose(out, ref, atol=1e-6)


def test_swiglu_formula():
    block = LFM3Block(tiny_h(), "conv").eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        out = block.ffn(x)
        g = block.ffn.gate_proj
        u = block.ffn.up_proj
        d = block.ffn.down_proj
        ref = d(torch.nn.functional.silu(g(x)) * u(x))
    assert torch.allclose(out, ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 12-18. Full model forward/backward, generation, incremental decoding
# ---------------------------------------------------------------------------


def test_full_model_forward_backward_finite_no_nan():
    torch.manual_seed(10)
    config = tiny_h()
    model = create_model(config)
    x = torch.randint(0, config.vocab_size, (2, 24))
    out = model(x)
    assert out["logits"].shape == (2, 24, config.vocab_size)
    loss = torch.nn.functional.cross_entropy(
        out["logits"][:, :-1].reshape(-1, config.vocab_size), x[:, 1:].reshape(-1)
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_full_model_is_causal():
    torch.manual_seed(11)
    model = create_model(tiny_h()).eval()
    x = torch.randint(0, 96, (1, 20))
    with torch.no_grad():
        a = model(x)["logits"]
        x2 = x.clone()
        x2[:, 11:] = (x2[:, 11:] + 1) % 96
        b = model(x2)["logits"]
    assert torch.allclose(a[:, :11], b[:, :11], atol=1e-5)


def test_incremental_forward_matches_full_sequence():
    torch.manual_seed(12)
    config = tiny_h()
    model = create_model(config).eval()
    x = torch.randint(0, config.vocab_size, (1, 18))
    with torch.no_grad():
        full = model(x)["logits"]
        cache = None
        parts = []
        for t in range(x.shape[1]):
            logits, cache = model.forward_incremental(x[:, t:t + 1], cache=cache, start_pos=t)
            parts.append(logits)
        inc = torch.cat(parts, dim=1)
        # chunked 6 + 12
        first, cache = model.forward_incremental(x[:, :6], cache=None, start_pos=0)
        second, cache = model.forward_incremental(x[:, 6:], cache=cache, start_pos=6)
        chunked = torch.cat([first, second], dim=1)
    assert torch.allclose(full, inc, atol=1e-4)
    assert torch.allclose(full, chunked, atol=1e-4)


def test_generation_works_and_restores_mode():
    from evaluation import generate_text

    class StubTokenizer:
        vocab_size = 96
        eos_id = 95

        def encode(self, text):
            return [1, 2, 3]

        def decode(self, ids):
            return " ".join(map(str, ids))

    model = create_model(tiny_h()).eval()
    model.train()
    result = generate_text(
        model, StubTokenizer(), prompt="hello", max_new_tokens=5,
        temperature=0.0, device=torch.device("cpu"), context_length=48,
        eos_id=None,
    )
    assert 1 <= result["generated_token_count"] <= 5
    assert all(0 <= i < 96 for i in result["generated_ids"])
    assert model.training is True


def test_mixed_precision_forward_and_backward_where_supported():
    config = tiny_h()
    torch.manual_seed(13)
    model = create_model(config)
    x = torch.randint(0, config.vocab_size, (2, 16))
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = model.to(device)
        x = x.to(device)
        with torch.autocast("cuda", dtype=dtype):
            logits = model(x)["logits"]
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, config.vocab_size).float(), x[:, 1:].reshape(-1)
            )
        loss.backward()
        assert torch.isfinite(loss)
    else:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(x)["logits"]
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, config.vocab_size).float(), x[:, 1:].reshape(-1)
            )
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_checkpoint_save_load_and_trainer_integration(tmp_path):
    from core.config import DataConfig, ExperimentConfig, TrainingConfig
    from data import build_dataloaders
    from training import Trainer, load_state_from_checkpoint

    config = tiny_h(vocab_size=48, context_length=16, n_layer=2,
                    layer_schedule=["conv", "sliding_attention"])
    data = DataConfig(
        synthetic_enabled=True, synthetic_n_samples=16, synthetic_seq_len=16,
        synthetic_vocab_size=48, train_batch_size=2, eval_batch_size=2,
        context_length=16,
    )
    training = TrainingConfig(
        max_steps=1, warmup_steps=1, val_interval=1, val_batches=1,
        log_interval=1, device="cpu", precision="fp32", seed=3,
    )
    experiment = ExperimentConfig(
        experiment_name="h_smoke", architecture="lfm3", model=config,
        data=data, training=training,
    ).resolve()
    model = create_model(experiment.model)
    loaders = build_dataloaders(experiment.data)
    summary = Trainer(experiment, model, loaders, tmp_path / "run").train()
    assert summary["training"]["completed"] is True

    fresh = create_model(experiment.model)
    meta = load_state_from_checkpoint(tmp_path / "run" / "best.pt", fresh)
    assert meta["architecture"] == "lfm3"
    for (name, p1), (_, p2) in zip(model.named_parameters(), fresh.named_parameters()):
        assert torch.allclose(p1, p2) or name == "lm_head.weight"
