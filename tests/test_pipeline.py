"""Integration tests: data loading, training step, validation, checkpoint
save/resume, config loading, experiment isolation, generation per arch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from jamshid_lab.config.base import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    TrainingConfig,
)
from jamshid_lab.data import build_dataloaders
from jamshid_lab.evaluation import evaluate_loss, generate_text
from jamshid_lab.models import create_model, count_trainable_parameters
from jamshid_lab.training import Trainer, load_state_from_checkpoint

from conftest import ARCHITECTURE_KEYS, tiny_model_config


def make_smoke_experiment(arch: str, name: str, max_steps: int = 2,
                          val_interval: int = 2) -> ExperimentConfig:
    """Tiny synthetic experiment on CPU (fast, deterministic)."""
    model_cfg = tiny_model_config(
        arch,
        vocab_size=48,
        context_length=24,
        dropout=0.0,
    )
    data_cfg = DataConfig(
        synthetic_enabled=True,
        synthetic_n_samples=40,
        synthetic_seq_len=24,
        synthetic_vocab_size=48,
        synthetic_pattern="markov",
        synthetic_seed=3,
        train_batch_size=4,
        eval_batch_size=4,
        context_length=24,
        num_workers=0,
    )
    train_cfg = TrainingConfig(
        max_steps=max_steps,
        grad_accum_steps=2,
        learning_rate=1e-3,
        warmup_steps=1,
        val_interval=val_interval,
        val_batches=1,
        log_interval=1,
        keep_last_k=1,
        seed=7,
        device="cpu",
        precision="fp32",
    )
    return ExperimentConfig(
        experiment_name=name,
        architecture=arch,
        model=model_cfg,
        data=data_cfg,
        training=train_cfg,
        eval=EvalConfig(generation_enabled=False),
    ).resolve()


class TestDataPipeline:
    def test_synthetic_dataloaders_shapes(self):
        data_cfg = DataConfig(
            synthetic_enabled=True, synthetic_n_samples=32, synthetic_seq_len=16,
            synthetic_vocab_size=32, synthetic_pattern="markov",
            train_batch_size=4, eval_batch_size=4, num_workers=0,
        ).resolve()
        loaders = build_dataloaders(data_cfg)
        assert set(loaders) == {"train", "validation"}
        x, y = next(iter(loaders["train"]))
        assert x.shape == (4, 15) and y.shape == (4, 15)
        assert x.dtype == torch.int64
        assert int(x.max()) < 32
        assert torch.equal(y[:, :-1], x[:, 1:])

    def test_real_dataset_validation_rejects_missing_dir(self, tmp_path):
        from jamshid_lab.data import U13ValidationError, validate_dataset_metadata

        with pytest.raises(U13ValidationError):
            validate_dataset_metadata(tmp_path)


class TestTrainingLoop:
    def test_training_step_validation_and_checkpoint(self, tmp_path):
        config = make_smoke_experiment("pure_mamba", "it_train", max_steps=2,
                                       val_interval=2)
        model = create_model(config.model)
        loaders = build_dataloaders(config.data)
        trainer = Trainer(config, model, loaders, tmp_path / "run")
        summary = trainer.train()

        assert summary["training"]["completed"] is True
        assert summary["training"]["global_steps"] == 2
        assert summary["training"]["optimizer_steps"] == 2
        assert summary["training"]["best_validation_loss"] is not None
        assert summary["model"]["trainable_parameters"] == count_trainable_parameters(model)

        run_dir = tmp_path / "run"
        assert (run_dir / "latest.pt").exists()
        assert (run_dir / "best.pt").exists()
        assert (run_dir / "metrics.jsonl").exists()
        assert (run_dir / "summary.json").exists()
        metrics = [
            json.loads(line)
            for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(m["kind"] == "initial" for m in metrics if "kind" in m)
        assert any(m["step"] == 2 for m in metrics)
        # Restore best checkpoint into a fresh model.
        fresh = create_model(config.model)
        meta = load_state_from_checkpoint(run_dir / "best.pt", fresh)
        assert meta["architecture"] == "pure_mamba"


class TestCheckpointResume:
    def test_resume_continues_from_saved_step(self, tmp_path):
        run_dir = tmp_path / "resume_run"
        config = make_smoke_experiment("baseline", "it_resume", max_steps=2,
                                       val_interval=2)
        model = create_model(config.model)
        loaders = build_dataloaders(config.data)
        trainer = Trainer(config, model, loaders, run_dir)
        summary1 = trainer.train()
        assert summary1["training"]["global_steps"] == 2

        # Longer max_steps: resume must pick up at step 2 and continue to 4.
        config2 = make_smoke_experiment("baseline", "it_resume", max_steps=4,
                                        val_interval=2)
        model2 = create_model(config2.model)
        trainer2 = Trainer(config2, model2, loaders, run_dir)
        trainer2.maybe_resume()
        assert trainer2.global_step == 2
        assert trainer2.optimizer_steps == 2
        summary2 = trainer2.train()
        assert summary2["training"]["global_steps"] == 4
        assert summary2["training"]["resumed"] is True

    def test_resume_rejects_mismatched_model(self, tmp_path):
        run_dir = tmp_path / "mismatch_run"
        config = make_smoke_experiment("baseline", "it_mismatch", max_steps=2,
                                       val_interval=2)
        model = create_model(config.model)
        loaders = build_dataloaders(config.data)
        Trainer(config, model, loaders, run_dir).train()

        other = make_smoke_experiment("pure_mamba", "it_mismatch", max_steps=2,
                                      val_interval=2)
        model_other = create_model(other.model)
        trainer = Trainer(other, model_other, loaders, run_dir)
        with pytest.raises(RuntimeError):
            trainer.maybe_resume()


class TestExperimentIsolation:
    def test_two_experiments_write_to_separate_directories(self, tmp_path):
        for name, arch in (("iso_a", "baseline"), ("iso_b", "pure_mamba")):
            config = make_smoke_experiment(arch, name, max_steps=1, val_interval=1)
            model = create_model(config.model)
            loaders = build_dataloaders(config.data)
            Trainer(config, model, loaders, tmp_path / name).train()
        a_files = {p.name for p in (tmp_path / "iso_a").iterdir()}
        b_files = {p.name for p in (tmp_path / "iso_b").iterdir()}
        assert "latest.pt" in a_files and "latest.pt" in b_files
        assert a_files == b_files
        summary_a = json.loads((tmp_path / "iso_a" / "summary.json").read_text())
        summary_b = json.loads((tmp_path / "iso_b" / "summary.json").read_text())
        assert summary_a["architecture"] == "baseline"
        assert summary_b["architecture"] == "pure_mamba"


class _StubTokenizer:
    """Minimal tokenizer stand-in for generation tests (no Hekmat needed)."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.eos_id = vocab_size - 1

    def encode(self, text: str) -> list[int]:
        ids = [ord(ch) % (self.vocab_size - 1) for ch in text]
        return ids[:8] or [1]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


class TestAutoregressiveGeneration:
    @pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
    def test_generate_returns_valid_tokens(self, arch):
        cfg = tiny_model_config(arch, vocab_size=48, context_length=24)
        model = create_model(cfg).eval()
        tok = _StubTokenizer(48)
        result = generate_text(
            model, tok, prompt="hello", max_new_tokens=5,
            temperature=0.0, device=torch.device("cpu"), context_length=24,
            eos_id=tok.eos_id,
        )
        assert 1 <= result["generated_token_count"] <= 5
        assert len(result["generated_ids"]) == result["generated_token_count"]
        assert all(0 <= i < 48 for i in result["generated_ids"])
        assert isinstance(result["generated_text"], str)

    def test_greedy_generation_matches_manual_loop(self):
        torch.manual_seed(0)
        cfg = tiny_model_config("baseline", vocab_size=48, context_length=24)
        model = create_model(cfg).eval()
        tok = _StubTokenizer(48)
        prompt_ids = tok.encode("hello")
        with torch.no_grad():
            logits = model(torch.tensor([prompt_ids]))["logits"][0, -1]
            expected = int(logits.argmax())
        result = generate_text(
            model, tok, prompt="hello", max_new_tokens=1, temperature=0.0,
            device=torch.device("cpu"), context_length=24, eos_id=None,
        )
        # First generated token equals greedy argmax of prompt logits.
        with torch.no_grad():
            logits_from_result = model(
                torch.tensor([prompt_ids])
            )["logits"][0, -1]
            expected2 = int(logits_from_result.argmax())
        assert result["generated_ids"][0] == expected2
        assert expected == expected2


def test_new_checkpoints_load_with_weights_only(tmp_path):
    from jamshid_lab.training import load_checkpoint_payload

    config = make_smoke_experiment("baseline", "safe_ckpt", max_steps=1, val_interval=1)
    model = create_model(config.model)
    loaders = build_dataloaders(config.data)
    Trainer(config, model, loaders, tmp_path / "safe_ckpt").train()
    payload = load_checkpoint_payload(tmp_path / "safe_ckpt" / "latest.pt")
    assert payload["version"] == 3
    assert isinstance(payload["rng"]["numpy"]["state"], list)


def test_trainer_moves_model_to_resolved_device(tmp_path):
    config = make_smoke_experiment("baseline", "device_move", max_steps=1, val_interval=1)
    model = create_model(config.model)
    loaders = build_dataloaders(config.data)
    trainer = Trainer(config, model, loaders, tmp_path / "device_move")
    assert next(trainer.model.parameters()).device == trainer.device


def test_trainer_saves_periodic_checkpoint_without_validation(tmp_path):
    config = make_smoke_experiment("baseline", "ckpt_periodic", max_steps=3, val_interval=10)
    config.training.ckpt_interval = 1
    model = create_model(config.model)
    loaders = build_dataloaders(config.data)
    run_dir = tmp_path / "ckpt_periodic"
    Trainer(config, model, loaders, run_dir).train()
    assert (run_dir / "step_00000001.pt").exists() or (run_dir / "step_00000003.pt").exists()


def test_gradient_accumulation_reports_unscaled_mean_loss(tmp_path):
    from jamshid_lab.modules.losses import next_token_loss

    config = make_smoke_experiment("baseline", "accum_loss", max_steps=1, val_interval=1)
    model = create_model(config.model)
    loaders = build_dataloaders(config.data)
    trainer = Trainer(config, model, loaders, tmp_path / "accum_loss")
    batches = [next(iter(loaders["train"])), next(iter(loaders["validation"]))]
    trainer._next_train_batch = iter(batches).__next__
    model.eval()
    with torch.no_grad():
        losses = [next_token_loss(model(x)["logits"], y).item() for x, y in batches]
    expected = sum(losses) / len(losses)
    stats = trainer._train_step()
    assert stats["loss"] == pytest.approx(expected, rel=1e-5)


def test_throughput_benchmark_restores_model_mode():
    from jamshid_lab.evaluation import throughput_benchmark

    config = make_smoke_experiment("baseline", "bench", max_steps=1, val_interval=1)
    model = create_model(config.model)
    model.train()
    result = throughput_benchmark(
        model, torch.device("cpu"), config.model.vocab_size,
        seq_len=8, batch_size=2, warmup_steps=0, measure_steps=1,
    )
    assert result["forward_tokens_per_second"] > 0
    assert result["training_tokens_per_second"] > 0
    assert model.training is True


@pytest.mark.parametrize("arch", ARCHITECTURE_KEYS)
def test_every_architecture_supports_training_backward(arch, tmp_path):
    from conftest import tiny_model_config

    model_config = tiny_model_config(
        arch, vocab_size=48, context_length=24, dropout=0.0,
    )
    data_config = DataConfig(
        synthetic_enabled=True, synthetic_n_samples=8,
        synthetic_seq_len=24, synthetic_vocab_size=48,
        train_batch_size=2, eval_batch_size=2, context_length=24,
    )
    training_config = TrainingConfig(
        max_steps=1, grad_accum_steps=1, warmup_steps=1,
        val_interval=1, val_batches=1, log_interval=1,
        device="cpu", precision="fp32",
    )
    config = ExperimentConfig(
        experiment_name=f"backward_{arch}", architecture=arch,
        model=model_config, data=data_config, training=training_config,
    ).resolve()
    loaders = build_dataloaders(config.data)
    trainer = Trainer(config, create_model(config.model), loaders, tmp_path / arch)
    stats = trainer._train_step()
    assert stats["loss"] > 0
    assert trainer.optimizer_steps == 1
    assert stats["skipped"] is False


def test_resume_rejects_mismatched_data_signature(tmp_path):
    run_dir = tmp_path / "data_signature"
    config = make_smoke_experiment("baseline", "data_signature", max_steps=1, val_interval=1)
    loaders = build_dataloaders(config.data)
    Trainer(config, create_model(config.model), loaders, run_dir).train()

    changed = make_smoke_experiment("baseline", "data_signature", max_steps=2, val_interval=1)
    changed.data.synthetic_seed += 100
    changed.resolve()
    changed_loaders = build_dataloaders(changed.data)
    trainer = Trainer(changed, create_model(changed.model), changed_loaders, run_dir)
    with pytest.raises(RuntimeError, match="model, data or training signature"):
        trainer.maybe_resume()


def test_zero_grad_clip_still_skips_nonfinite_gradients(tmp_path):
    config = make_smoke_experiment("baseline", "nan_gradient", max_steps=1, val_interval=1)
    config.training.grad_clip = 0.0
    loaders = build_dataloaders(config.data)
    trainer = Trainer(config, create_model(config.model), loaders, tmp_path / "nan_gradient")
    parameter = next(trainer.model.parameters())
    hook = parameter.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    try:
        stats = trainer._train_step()
    finally:
        hook.remove()
    assert stats["skipped"] is True
    assert trainer.optimizer_steps == 0
    assert trainer.skipped_updates == 1


def test_evaluation_preserves_model_mode():
    config = make_smoke_experiment("baseline", "eval_mode", max_steps=1, val_interval=1)
    model = create_model(config.model)
    loaders = build_dataloaders(config.data)
    model.train()
    result = evaluate_loss(model, loaders["validation"], torch.device("cpu"), __import__("contextlib").nullcontext(), max_batches=1)
    assert result["batches"] == 1
    assert model.training is True
    model.eval()
    evaluate_loss(model, loaders["validation"], torch.device("cpu"), __import__("contextlib").nullcontext(), max_batches=1)
    assert model.training is False


def test_generation_preserves_model_mode():
    config = make_smoke_experiment("baseline", "gen_mode", max_steps=1, val_interval=1)
    model = create_model(config.model)
    tokenizer = _StubTokenizer(config.model.vocab_size)
    model.train()
    generate_text(
        model, tokenizer, prompt="hello", max_new_tokens=1,
        temperature=0.0, device=torch.device("cpu"), context_length=24,
    )
    assert model.training is True


def test_dataloader_batch_cursor_restores_shuffle_order(tmp_path):
    config = make_smoke_experiment("baseline", "cursor_order", max_steps=1, val_interval=1)
    first_loaders = build_dataloaders(config.data)
    first = Trainer(
        config, create_model(config.model), first_loaders, tmp_path / "cursor_first"
    )
    consumed = [first._next_train_batch() for _ in range(3)]
    expected = first._next_train_batch()
    assert len(consumed) == 3

    second_loaders = build_dataloaders(config.data)
    resumed = Trainer(
        config, create_model(config.model), second_loaders, tmp_path / "cursor_second"
    )
    resumed.batches_in_epoch = 3
    actual = resumed._next_train_batch()
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert resumed.batches_in_epoch == 4
