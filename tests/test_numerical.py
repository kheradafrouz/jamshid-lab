"""Numerical tests: NaN/Inf detection, gradient stability, mixed precision
(where supported), and comparison against reference implementations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from jamshid_lab.models import create_model
from jamshid_lab.modules.positional_encoding import apply_rope, build_rope_cache
from jamshid_lab.modules.retention import MultiScaleRetention
from jamshid_lab.modules.ssm import selective_scan

from conftest import ARCHITECTURE_KEYS, tiny_model_config, cuda_available


def _assert_finite(t: torch.Tensor, msg: str) -> None:
    assert torch.isfinite(t).all(), msg


class TestNaNInfDetection:
    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_forward_logits_and_loss_finite(self, arch):
        torch.manual_seed(0)
        cfg = tiny_model_config(arch)
        model = create_model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            out = model(x, labels=y)
        _assert_finite(out["logits"], f"{arch}: non-finite logits")
        _assert_finite(out["loss"], f"{arch}: non-finite loss")
        assert math.isfinite(out["loss"].item())

    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_training_step_produces_finite_grads(self, arch):
        torch.manual_seed(1)
        cfg = tiny_model_config(arch)
        model = create_model(cfg)
        model.train()
        x = torch.randint(0, cfg.vocab_size, (2, 12))
        y = torch.randint(0, cfg.vocab_size, (2, 12))
        out = model(x, labels=y)
        out["loss"].backward()
        any_grad = False
        for name, p in model.named_parameters():
            if p.grad is not None:
                any_grad = True
                _assert_finite(p.grad, f"{arch}: non-finite grad in {name}")
        assert any_grad, f"{arch}: no gradients produced"

    def test_nan_input_is_detected_by_isfinite_guard(self):
        # A deliberately NaN loss must be caught by the trainer's guard.
        from jamshid_lab.training.engine import Trainer

        config = None
        try:
            config = _make_cpu_experiment("baseline")
        except Exception:  # pragma: no cover
            pytest.skip("helper unavailable")
        model = create_model(config.model)
        # Inject NaN into a parameter to force a non-finite loss.
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(float("nan"))
                break
        from jamshid_lab.data import build_dataloaders

        loaders = build_dataloaders(config.data)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(config, model, loaders, tmp)
            try:
                with pytest.raises(FloatingPointError):
                    trainer._train_step()
            finally:
                trainer.close()


def _make_cpu_experiment(arch: str):
    from jamshid_lab.config.base import DataConfig, EvalConfig, ExperimentConfig, TrainingConfig

    model_cfg = tiny_model_config(arch, vocab_size=48, context_length=24)
    data_cfg = DataConfig(
        synthetic_enabled=True, synthetic_n_samples=24, synthetic_seq_len=24,
        synthetic_vocab_size=48, synthetic_pattern="markov",
        train_batch_size=4, eval_batch_size=4, context_length=24, num_workers=0,
    )
    train_cfg = TrainingConfig(
        max_steps=1, val_interval=1, val_batches=1, warmup_steps=1,
        device="cpu", precision="fp32", keep_last_k=0,
    )
    return ExperimentConfig(
        experiment_name="nan_guard", architecture=arch, model=model_cfg,
        data=data_cfg, training=train_cfg, eval=EvalConfig(),
    ).resolve()


class TestGradientStability:
    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_grad_norm_reasonable_and_clipped(self, arch):
        torch.manual_seed(2)
        cfg = tiny_model_config(arch)
        model = create_model(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 12))
        y = torch.randint(0, cfg.vocab_size, (2, 12))
        loss = model(x, labels=y)["loss"]
        loss.backward()
        norms = [
            p.grad.float().norm().item()
            for p in model.parameters() if p.grad is not None
        ]
        total = math.sqrt(sum(n * n for n in norms))
        assert math.isfinite(total)
        assert total > 0.0
        clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        assert math.isfinite(float(clipped))


class TestMixedPrecision:
    @pytest.mark.skipif(not cuda_available, reason="CUDA not available")
    @pytest.mark.parametrize("dtype", ["bf16", "fp16"])
    def test_autocast_forward_backward_finite(self, dtype):
        device = torch.device("cuda")
        torch.manual_seed(3)
        for arch in ("baseline", "pure_mamba", "dpgm_hybrid"):
            cfg = tiny_model_config(arch)
            model = create_model(cfg).to(device)
            x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
            y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
            amp_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, labels=y)
                loss = out["loss"]
            if dtype == "fp16":
                scaler = torch.amp.GradScaler("cuda")
                scaler.scale(loss).backward()
                scaler.unscale_(torch.optim.SGD(model.parameters(), lr=0.0))
                scaler.step(torch.optim.SGD(model.parameters(), lr=0.0))
                scaler.update()
            else:
                loss.backward()
            assert torch.isfinite(out["loss"]), f"{arch} {dtype}: non-finite loss"
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"{arch} {dtype}: non-finite grad"
            del model
            torch.cuda.empty_cache()

    @pytest.mark.skipif(not cuda_available, reason="CUDA not available")
    def test_bf16_supported_probe(self):
        # Informational: RTX 3050 (sm86) supports bf16.
        assert isinstance(torch.cuda.is_bf16_supported(), bool)


class TestReferenceComparisons:
    def test_selective_scan_matches_closed_form_constant_coefficients(self):
        """When dt, B, C are constant over time the S6 recurrence has a
        closed form: h_t = sum_{s<=t} (dA)^(t-s) (dt B x_s)."""
        torch.manual_seed(7)
        Bsz, T, E, N = 1, 6, 3, 2
        x = torch.randn(Bsz, T, E)
        dt_val = torch.full((Bsz, T, E), 0.1)
        A_log = torch.zeros(E, N)  # A = -1
        Bc = torch.ones(Bsz, T, N) * 0.5
        Cc = torch.ones(Bsz, T, N) * 0.7
        D = torch.zeros(E)
        y = selective_scan(x, dt_val, A_log, Bc, Cc, D, chunk_size=4)
        dA = math.exp(0.1 * (-1.0))
        coeff = 0.1 * 0.5
        ref = torch.zeros(Bsz, T, E, dtype=torch.float64)
        for t in range(T):
            h = torch.zeros(Bsz, E, N, dtype=torch.float64)
            for s in range(t + 1):
                h = h + (dA ** (t - s)) * coeff * x[:, s].double().unsqueeze(-1)
            ref[:, t] = (h * 0.7).sum(-1)
        assert torch.allclose(y.double(), ref, atol=1e-4)

    def test_retention_parallel_matches_recurrent_reference(self):
        torch.manual_seed(8)
        ret = MultiScaleRetention(16, n_head=2, decay_base=2.0).eval()
        x = torch.randn(1, 7, 16)
        with torch.no_grad():
            y_parallel = ret(x, mode="parallel")
        # Explicit O(T^2) reference formula.
        B, T, _ = x.shape
        q = ret.q_proj(x).view(B, T, 2, 8) * (8 ** -0.5)
        k = ret.k_proj(x).view(B, T, 2, 8)
        v = ret.v_proj(x).view(B, T, 2, 8)
        out = torch.zeros(B, T, 2, 8, dtype=torch.float64)
        for t in range(T):
            for h in range(2):
                acc = torch.zeros(B, 8, dtype=torch.float64)
                for s in range(t + 1):
                    w = ret.gammas[h].item() ** (t - s)
                    score = (q[:, t, h].double() * k[:, s, h].double()).sum(
                        dim=-1, keepdim=True
                    )
                    acc = acc + w * score * v[:, s, h].double()
                out[:, t, h] = acc
        out = out.float().reshape(B, T, 16) * F.silu(ret.gate_proj(x))
        ref = ret.out_proj(out)
        assert torch.allclose(y_parallel, ref, atol=1e-4)

    def test_baseline_matches_legacy_implementation(self):
        """The new baseline must compute exactly what the frozen legacy
        package computes given the same weights."""
        legacy_dir = Path(__file__).resolve().parents[2] / "architecture" / "jamshid_12m_v0_0_1"
        if not (legacy_dir / "jamshid" / "model.py").exists():
            pytest.skip("legacy architecture package not present")
        sys.path.insert(0, str(legacy_dir))
        try:
            from jamshid.config import GPT2Config as LegacyConfig
            from jamshid.model import GPT2Model as LegacyModel
        finally:
            sys.path.remove(str(legacy_dir))

        from jamshid_lab.config.base import ModelConfig

        new_cfg = ModelConfig(architecture="baseline", vocab_size=128, n_positions=32,
                              n_embd=32, n_layer=2, n_head=4, dropout=0.0)
        legacy_cfg = LegacyConfig(vocab_size=128, n_positions=32, n_embd=32,
                                  n_layer=2, n_head=4, dropout=0.0)
        new_model = create_model(new_cfg).eval()
        legacy = LegacyModel(legacy_cfg).eval()
        legacy.load_state_dict(new_model.state_dict(), strict=True)

        torch.manual_seed(9)
        x = torch.randint(0, 128, (2, 20))
        with torch.no_grad():
            y_new = new_model(x)["logits"]
            y_legacy = legacy(x)["logits"]
        assert torch.allclose(y_new, y_legacy, atol=1e-5)

    def test_rope_matches_complex_multiplication_form(self):
        torch.manual_seed(10)
        seq_len, dim = 5, 8
        cos, sin = build_rope_cache(seq_len, dim)
        x = torch.randn(1, 1, seq_len, dim)
        y = apply_rope(x, cos, sin)
        # Reference: treat pairs as complex numbers and multiply by exp(i m theta).
        half = dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(half).float() / half))
        for m in range(seq_len):
            for i in range(half):
                a, b = x[0, 0, m, i].item(), x[0, 0, m, i + half].item()
                angle = m * inv_freq[i].item()
                ca, sa = math.cos(angle), math.sin(angle)
                assert abs(y[0, 0, m, i].item() - (a * ca - b * sa)) < 1e-4
                assert abs(y[0, 0, m, i + half].item() - (a * sa + b * ca)) < 1e-4
