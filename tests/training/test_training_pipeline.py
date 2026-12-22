"""Tests for the configuration-driven training pipeline and experiment metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from core.config import available_model_ids
from core.model_factory import create_model, model_metadata
from training.compare import run_training_comparison
from training.runner import build_experiment_config, run_training_experiment


def _small_smoke_overrides():
    return [
        "data.synthetic_n_samples=32",
        "data.synthetic_vocab_size=128",
        "data.synthetic_seq_len=16",
        "data.train_batch_size=2",
        "data.eval_batch_size=2",
        "data.context_length=16",
        "model.vocab_size=128",
        "model.context_length=16",
        "model.n_positions=16",
        "training.max_steps=2",
        "training.val_interval=2",
        "training.val_batches=1",
        "training.ckpt_interval=2",
        "training.device=cpu",
        "training.precision=fp32",
        "training.warmup_steps=1",
    ]


def test_build_config_from_model_toml_and_overrides():
    config, source = build_experiment_config(
        "model_a", preset="smoke", overrides=_small_smoke_overrides(),
        experiment_name="unit_smoke",
    )
    assert source.name == "model_a.toml"
    assert config.architecture == "mamba_gqa"
    assert config.model.vocab_size == 128
    assert config.data.synthetic_enabled is True
    assert config.training.max_steps == 2
    assert config.experiment_name == "unit_smoke"


def test_build_config_rejects_unknown_override():
    with pytest.raises(Exception):
        build_experiment_config(
            "model_a", preset="smoke", overrides=["training.no_such_field=1"]
        )


def test_training_run_writes_full_metadata_and_checkpoints(tmp_path):
    config, source = build_experiment_config(
        "model_g", preset="smoke", overrides=_small_smoke_overrides(),
        experiment_name="unit_g",
    )
    run_dir = tmp_path / "unit_g"
    summary, metadata = run_training_experiment(config, run_dir, source_toml=source)

    assert summary["training"]["completed"] is True
    assert summary["training"]["global_steps"] == 2
    assert summary["training"]["optimizer_steps"] == 2
    assert summary["training"]["tokens_seen"] > 0
    assert summary["environment"]["git_commit"] is not None
    assert summary["environment"]["pytorch"]
    assert summary["model"]["total_parameters"] == metadata["total_parameters"]

    for name in (
        "config.toml", "resolved_config.json", "environment.json",
        "model_metadata.json", "metrics.jsonl", "summary.json",
        "latest.pt", "best.pt", "reports/report.md",
    ):
        assert (run_dir / name).is_file(), name

    records = [json.loads(line) for line in
               (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert any(r.get("kind") == "validation" for r in records)
    assert all("step" in r for r in records)
    summary_disk = json.loads((run_dir / "summary.json").read_text())
    assert summary_disk["architecture"] == "gated_conv_hybrid"
    assert summary_disk["resolved_config"]["model"]["vocab_size"] == 128


def test_resume_continues_training_and_restores_tokens(tmp_path):
    overrides = _small_smoke_overrides()
    config, source = build_experiment_config(
        "model_a", preset="smoke", overrides=overrides, experiment_name="unit_resume",
    )
    run_dir = tmp_path / "unit_resume"
    summary1, _ = run_training_experiment(config, run_dir, source_toml=source)
    assert summary1["training"]["global_steps"] == 2
    first_tokens = summary1["training"]["tokens_seen"]

    config2, source2 = build_experiment_config(
        "model_a", preset="smoke",
        overrides=[o if not o.startswith("training.max_steps=") else "training.max_steps=4"
                   for o in overrides],
        experiment_name="unit_resume",
    )
    summary2, _ = run_training_experiment(config2, run_dir, source_toml=source2)
    assert summary2["training"]["global_steps"] == 4
    assert summary2["training"]["resumed"] is True
    assert summary2["training"]["tokens_seen"] > first_tokens


def test_max_tokens_budget_stops_training(tmp_path):
    overrides = _small_smoke_overrides() + [
        "training.max_steps=50", "training.max_tokens=100",
    ]
    config, source = build_experiment_config(
        "model_g", preset="smoke", overrides=overrides, experiment_name="unit_tokens",
    )
    summary, _ = run_training_experiment(config, tmp_path / "tokens", source_toml=source)
    assert summary["training"]["global_steps"] < 50
    assert summary["training"]["tokens_seen"] >= 100


def test_training_comparison_produces_reports_and_charts(tmp_path):
    payload = run_training_comparison(
        "model_g,model_h",
        preset="smoke",
        max_steps=1,
        eval_every=1,
        eval_batches=1,
        ckpt_interval=1,
        overrides=_small_smoke_overrides()[0:9] + [
            "training.val_batches=1", "training.device=cpu", "training.precision=fp32",
            "training.warmup_steps=1",
        ],
        output_root=tmp_path,
        run_tag="cmp_unit",
    )
    assert payload["completed"] == 2 and payload["failed"] == 0
    run_dir = Path(payload["output_dir"])
    for name in (
        "comparison_results.json", "comparison_results.csv",
        "comparison_report.md", "charts/training_loss.svg",
        "charts/validation_loss.svg", "charts/validation_perplexity.svg",
        "chart_data/training_loss.csv",
    ):
        assert (run_dir / name).is_file(), name
    # Chart data comes from actual metrics written by the runs.
    csv_text = (run_dir / "chart_data" / "training_loss.csv").read_text()
    assert "model_g" in csv_text and "model_h" in csv_text
