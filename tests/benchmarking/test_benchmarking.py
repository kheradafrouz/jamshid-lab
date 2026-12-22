"""Tests for the benchmarking package and report generation."""

from __future__ import annotations

import csv
import json

import pytest
import torch

from benchmarking import (
    bar_chart,
    benchmark_model,
    line_chart,
    resolve_model_selection,
    run_benchmark_suite,
)
from core.config import DataConfig, ExperimentConfig, ModelConfig, TrainingConfig
from core.registry import available_architectures


def _tiny_config(model: str = "gated_conv_hybrid") -> ModelConfig:
    if model == "lfm3":
        return ModelConfig(
            architecture="lfm3", vocab_size=64, context_length=32, d_model=32,
            n_layer=2, layer_schedule=["conv", "sliding_attention"], n_head=4,
            n_kv_head=2, head_dim=8, conv_kernel=7, conv_bias=False,
            ffn_hidden=48, use_sandwich_norm=True, qk_norm=True, attn_gate=True,
            partial_rotary_factor=0.5, global_rope_theta=1e6,
            sliding_rope_theta=1e4, norm_type="rmsnorm", dropout=0.0,
        )
    return ModelConfig(
        architecture="gated_conv_hybrid", vocab_size=64, context_length=32,
        d_model=32, n_layer=2, layer_schedule=["conv", "sliding_attention"],
        n_head=4, n_kv_head=2, sliding_window=8, conv_kernel=7, conv_bias=False,
        ffn_hidden=48, norm_type="rmsnorm", dropout=0.0,
    )


@pytest.mark.parametrize("architecture", ["gated_conv_hybrid", "lfm3"])
def test_benchmark_model_measures_all_modes(architecture):
    model = _tiny_config(architecture)
    result = benchmark_model(
        model, model_id="tiny", device="cpu", precision="fp32",
        batch_sizes=[2], sequence_lengths=[16], warmup_iterations=0,
        measurement_iterations=2, repetitions=2, seed=1,
    )
    assert result["model"]["architecture"] == architecture
    assert result["model"]["total_parameters"] > 0
    assert result["model"]["total_parameters"] <= 12_000_000
    assert result["environment"]["pytorch"]
    assert result["model_config"]["architecture"] == architecture
    row = result["measurements"][0]
    assert row["skipped"] is False
    for mode in ("inference", "forward_backward", "optimizer_step"):
        assert row[mode]["tokens_per_second_median"] > 0
        assert row[mode]["latency_ms_per_iteration_median"] > 0
        assert len(row[mode]["tokens_per_second_runs"]) == 2
    assert row["memory"]["cuda_measured"] is False
    assert row["memory"]["peak_cuda_allocated_bytes"] is None
    assert row["initialization_seconds"] >= 0
    # JSON serializable
    json.dumps(result)


def test_benchmark_skips_sequence_longer_than_context():
    result = benchmark_model(
        _tiny_config(), device="cpu", precision="fp32", batch_sizes=[1],
        sequence_lengths=[64], warmup_iterations=0, measurement_iterations=1,
    )
    row = result["measurements"][0]
    assert row["skipped"] is True and "exceeds context" in row["skip_reason"]


def test_resolve_model_selection_variants():
    all_ids = resolve_model_selection("all")
    assert "base" in all_ids and "model_h" in all_ids
    assert resolve_model_selection("model_a,model_g") == ["model_a", "model_g"]
    assert resolve_model_selection("gpt2") == ["base"]
    assert resolve_model_selection("lfm3") == ["model_h"]
    assert resolve_model_selection("model_b,model_b") == ["model_b"]
    with pytest.raises(ValueError):
        resolve_model_selection("no_such_model")
    # Every registered architecture is reachable by model selection.
    for key in available_architectures():
        assert len(resolve_model_selection(key)) == 1


def test_benchmark_suite_outputs_json_csv_markdown_charts(tmp_path):
    payload = run_benchmark_suite(
        "model_g", batch_sizes=[1], sequence_lengths=[8],
        warmup_iterations=0, measurement_iterations=1, repetitions=1,
        device="cpu", precision="fp32", output_dir=tmp_path, seed=1,
    )
    run_dir = tmp_path / payload["run_id"]
    for name in (
        "results.json", "results.csv", "report.md",
        "charts/parameter_count.svg", "charts/inference_tokens_per_second.svg",
        "charts/train_tokens_per_second.svg",
        "charts/optimizer_step_tokens_per_second.svg",
        "chart_data/parameter_count.csv", "chart_data/inference_tokens_per_second.csv",
    ):
        assert (run_dir / name).is_file(), name
    data = json.loads((run_dir / "results.json").read_text())
    assert data["results"][0]["model"]["total_parameters"] == 9_201_920
    with (run_dir / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert int(rows[0]["total_parameters"]) == 9_201_920
    report = (run_dir / "report.md").read_text()
    assert "model_g" in report and "9,201,920" in report
    assert "n/a (CPU)" in report


def test_chart_functions_write_svg_and_data(tmp_path):
    svg = line_chart(
        {"a": [(1, 2.0), (2, 1.0)], "b": [(1, 3.0), (2, 2.0)]},
        title="loss", x_label="step", y_label="loss",
        svg_path=tmp_path / "line.svg", csv_path=tmp_path / "line.csv",
    )
    assert svg.is_file() and "<svg" in svg.read_text()
    assert "series,step,loss" in (tmp_path / "line.csv").read_text()

    svg = bar_chart(
        ["m1", "m2"], [10.0, 20.0], title="params", y_label="parameters",
        svg_path=tmp_path / "bar.svg", csv_path=tmp_path / "bar.csv",
    )
    assert svg.is_file() and "20" in svg.read_text()
    assert "m1,10.0" in (tmp_path / "bar.csv").read_text()
    with pytest.raises(ValueError):
        line_chart({}, title="x", x_label="x", y_label="y", svg_path=tmp_path / "bad.svg")
