"""Tests for the TOML-driven model registry, factory and parameter budget."""

from __future__ import annotations

import pytest

from core.config import (
    ModelConfig,
    available_model_ids,
    find_model_file,
    load_model_config,
    load_model_config_by_id,
    model_config_from_dict,
)
from core.config.loading import ConfigError, load_experiment_config
from core.model_factory import (
    ParameterBudgetError,
    count_parameters,
    count_trainable_parameters,
    create_model,
    model_metadata,
)
from core.registry import (
    ArchitectureRegistryError,
    available_architectures,
    get_architecture_info,
    resolve_architecture_name,
)

BUDGET = 12_000_000


def test_available_models_include_base_and_letters():
    ids = available_model_ids()
    for expected in ("base", "model_a", "model_b", "model_c", "model_d", "model_e", "model_f"):
        assert expected in ids


def test_legacy_aliases_resolve():
    assert resolve_architecture_name("gpt2") == "baseline"
    assert resolve_architecture_name("model_a") == "mamba_gqa"
    assert get_architecture_info("model_g").key == "gated_conv_hybrid"
    assert get_architecture_info("model_h").key == "lfm3"
    with pytest.raises(ArchitectureRegistryError):
        get_architecture_info("does_not_exist")


def test_find_model_file_by_stem_id_or_architecture():
    assert find_model_file("model_a").name == "model_a.toml"
    assert find_model_file("mamba_gqa").name == "model_a.toml"
    assert find_model_file("gpt2").name == "base.toml"


@pytest.mark.parametrize("model_id", ["base", "model_a", "model_b", "model_c", "model_d", "model_e", "model_f"])
def test_every_registered_model_config_builds_within_budget(model_id):
    config = load_model_config_by_id(model_id)
    model = create_model(config)
    total = count_parameters(model)
    assert total <= BUDGET
    assert total == count_trainable_parameters(model)
    meta = model_metadata(model, config)
    assert meta["total_parameters"] == total
    assert sum(meta["parameter_breakdown"].values()) == total


def test_adding_a_variant_requires_toml_only(tmp_path):
    source = find_model_file("model_a")
    text = source.read_text(encoding="utf-8")
    variant = tmp_path / "new_gpt2_experiment.toml"
    variant.write_text(
        text.replace('id = "model_a"', 'id = "new_gpt2_experiment"')
        .replace("n_layer = 12", "n_layer = 2")
        .replace("gqa_layers = [2, 5, 8, 11]", "gqa_layers = [1]"),
        encoding="utf-8",
    )
    config = load_model_config(variant)
    model = create_model(config)
    assert model.layer_composition() == {"mamba": 1, "gqa": 1}
    assert count_parameters(model) <= BUDGET


def test_parameter_budget_is_enforced():
    config = load_model_config_by_id("base")
    config.max_parameters = 1000
    with pytest.raises(ParameterBudgetError):
        create_model(config)


def test_unknown_model_field_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        model_config_from_dict({"architecture": "baseline", "model": {"not_a_field": 1}})


def test_strict_validation_rejects_invalid_values():
    with pytest.raises(ValueError):
        ModelConfig(architecture="lfm3", partial_rotary_factor=0.0)
    with pytest.raises(ValueError):
        ModelConfig(architecture="baseline", layer_schedule=["conv"], n_layer=2)
    with pytest.raises(ValueError):
        ModelConfig(architecture="lfm3", layer_schedule=["nonsense"], n_layer=1)


def test_experiment_config_accepts_model_toml_and_sections(tmp_path):
    path = tmp_path / "exp.toml"
    path.write_text(
        'experiment_name = "demo"\narchitecture = "baseline"\n'
        '[model]\nvocab_size = 128\nn_layer = 2\nn_head = 4\nn_embd = 64\n'
        'n_positions = 64\ncontext_length = 64\nffn_hidden = 256\n'
        '[data]\nsynthetic_enabled = true\nsynthetic_vocab_size = 128\n'
        'synthetic_seq_len = 32\nsynthetic_n_samples = 16\ntrain_batch_size = 2\n'
        'eval_batch_size = 2\ncontext_length = 32\n'
        '[training]\nmax_steps = 3\nmax_tokens = 1000\nval_interval = 1\n'
        '[benchmarking]\nwarmup_iterations = 1\nmeasurement_iterations = 2\n'
        'batch_sizes = [2, 4]\nsequence_lengths = [32]\nrepetitions = 2\n'
        '[checkpointing]\nsave_interval = 5\nkeep_last_k = 1\n',
        encoding="utf-8",
    )
    config = load_experiment_config(path)
    assert config.training.max_tokens == 1000
    assert config.benchmarking.batch_sizes == [2, 4]
    assert config.benchmarking.repetitions == 2
    assert config.training.ckpt_interval == 5
    assert config.training.keep_last_k == 1

    bad = tmp_path / "bad.toml"
    bad.write_text("[benchmarking]\nmeasurement_iterations = 0\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_experiment_config(bad)
