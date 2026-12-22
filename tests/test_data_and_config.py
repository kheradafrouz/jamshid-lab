"""Unit tests: the 13-bit packed dataset, synthetic corpora, config system."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from jamshid_lab.config.base import DataConfig, ModelConfig, TrainingConfig
from jamshid_lab.config.loading import (
    ConfigError,
    load_experiment_config,
    parse_override,
)
from jamshid_lab.data import (
    SyntheticLMDataset,
    U13Dataset,
    U13ValidationError,
    collate_token_windows,
)

BIT_WIDTH = 13
MASK = (1 << BIT_WIDTH) - 1


def pack_u13(tokens: list[int]) -> bytes:
    """Reference encoder: 13-bit tokens, little-endian, LSB-first."""
    bit_buffer = 0
    n_bits = 0
    out = bytearray()
    for token in tokens:
        bit_buffer |= token << n_bits
        n_bits += BIT_WIDTH
        while n_bits >= 8:
            out.append(bit_buffer & 0xFF)
            bit_buffer >>= 8
            n_bits -= 8
    if n_bits:
        out.append(bit_buffer & 0xFF)
    return bytes(out)


class TestU13Dataset:
    def test_decode_matches_reference(self, tmp_path):
        rng = np.random.default_rng(3)
        tokens = rng.integers(0, 8192, size=2000).astype(np.int64).tolist()
        packed = pack_u13(tokens)
        path = tmp_path / "train.u13"
        path.write_bytes(packed)

        dataset = U13Dataset(path, token_count=len(tokens), context_length=64)
        # Non-overlapping windows of 65 tokens, stride 64.
        assert dataset.block_count == (2000 - 65) // 64 + 1
        window = dataset[0]
        assert window.shape == (65,)
        assert window.tolist() == tokens[:65]

        # A window further into the file.
        idx = 7
        start = idx * 64
        assert dataset[idx].tolist() == tokens[start:start + 65]

        # Batch fetch equals per-item fetch.
        batch = dataset.__getitems__([1, 3, 5])
        assert np.array_equal(batch[0], dataset[1])
        assert np.array_equal(np.stack(batch)[2], dataset[5])

    def test_collate_shift_contract(self, tmp_path):
        tokens = list(range(300))
        path = tmp_path / "train.u13"
        path.write_bytes(pack_u13(tokens))
        dataset = U13Dataset(path, token_count=300, context_length=16)
        windows = [dataset[i] for i in range(4)]
        x, y = collate_token_windows(windows)
        assert x.shape == (4, 16) and y.shape == (4, 16)
        assert torch.equal(y[:, :-1], x[:, 1:])

    def test_rejects_invalid_ids(self, tmp_path):
        # A 13-bit value >= vocab_size must trip the range check.
        # 8001 is representable in 13 bits but outside this 8000-token vocab.
        tokens = [8001] * 200
        path = tmp_path / "bad.u13"
        path.write_bytes(pack_u13(tokens))
        dataset = U13Dataset(path, token_count=200, context_length=16,
                             vocab_size=8000)
        with pytest.raises((U13ValidationError, RuntimeError)):
            _ = dataset[0]

    def test_rejects_truncated_file(self, tmp_path):
        path = tmp_path / "short.u13"
        path.write_bytes(pack_u13(list(range(100))))
        with pytest.raises(U13ValidationError):
            U13Dataset(path, token_count=1000, context_length=16)

    def test_max_tokens_subset(self, tmp_path):
        tokens = list(range(2000))
        path = tmp_path / "train.u13"
        path.write_bytes(pack_u13(tokens))
        dataset = U13Dataset(path, token_count=2000, context_length=16,
                             max_tokens=200)
        assert dataset.token_count == 200
        assert len(dataset) == (200 - 17) // 16 + 1


class TestSyntheticDataset:
    def test_markov_dataset_learnable(self):
        ds = SyntheticLMDataset(n_samples=64, seq_len=32, vocab_size=64,
                                pattern="markov", seed=5)
        assert len(ds) == 64
        item = ds[0]
        assert item.shape == (32,)
        assert item.min() >= 0 and item.max() < 64
        assert ds.uniform_loss_baseline == pytest.approx(math.log(64))
        # Determinism
        ds2 = SyntheticLMDataset(n_samples=64, seq_len=32, vocab_size=64,
                                 pattern="markov", seed=5)
        assert np.array_equal(ds._data, ds2._data)

    def test_repeat_dataset_copies_phrases(self):
        ds = SyntheticLMDataset(n_samples=8, seq_len=24, vocab_size=32,
                                pattern="repeat", seed=2)
        item = ds[0]
        phrase_len = max(4, 24 // 8)
        assert phrase_len == 4
        # Every phrase_len-th token repeats.
        if phrase_len > 0:
            base = item[:phrase_len]
            for start in range(phrase_len, 24, phrase_len):
                chunk = item[start:start + phrase_len]
                expect = base[: len(chunk)]
                assert np.array_equal(chunk, expect)

    def test_zipf_dataset_statistics(self):
        ds = SyntheticLMDataset(n_samples=256, seq_len=32, vocab_size=100,
                                pattern="zipf", seed=1)
        data = ds._data
        counts = np.bincount(data.ravel(), minlength=100)
        # Zipf: rank-1 token dominates.
        assert counts.argmax() == 0


class TestConfigSystem:
    def test_model_config_validation(self):
        with pytest.raises(ValueError):
            ModelConfig(vocab_size=0)
        with pytest.raises(ValueError):
            ModelConfig(architecture="baseline", n_embd=100, n_head=7)
        cfg = ModelConfig(architecture="pure_mamba", d_model=64, n_head=4)
        cfg.validate()

    def test_layer_index_validation(self):
        with pytest.raises(ValueError):
            ModelConfig(architecture="mamba_gqa", gqa_layers=[13])
        with pytest.raises(ValueError):
            ModelConfig(
                architecture="conv_mamba_gqa",
                gqa_layers=[1], mamba_layers=[1],
            )

    def test_parse_override_scalars(self):
        assert parse_override("training.max_steps=50") == (
            ["training", "max_steps"], 50
        )
        assert parse_override("model.dropout=0.25") == (
            ["model", "dropout"], 0.25
        )
        assert parse_override("data.synthetic_enabled=true") == (
            ["data", "synthetic_enabled"], True
        )
        assert parse_override("model.gqa_layers=[2,5,8,11]") == (
            ["model", "gqa_layers"], [2, 5, 8, 11]
        )
        with pytest.raises(ConfigError):
            parse_override("max_steps=50")
        with pytest.raises(ConfigError):
            parse_override("training.max_steps")

    def test_load_experiment_config_toml_and_overrides(self, tmp_path):
        toml = tmp_path / "exp.toml"
        toml.write_text(
            'experiment_name = "unit"\n'
            'architecture = "baseline"\n'
            "\n"
            "[model]\n"
            "architecture = \"baseline\"\n"
            "dropout = 0.2\n"
            "\n"
            "[training]\n"
            "max_steps = 7\n",
            encoding="utf-8",
        )
        config = load_experiment_config(toml, ["training.max_steps=9"])
        assert config.experiment_name == "unit"
        assert config.model.dropout == 0.2
        assert config.training.max_steps == 9
        assert config.architecture == "baseline"

    def test_unknown_field_rejected(self, tmp_path):
        toml = tmp_path / "bad.toml"
        toml.write_text(
            "[model]\narchitecture = 'baseline'\nnot_a_field = 1\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            load_experiment_config(toml)

    def test_training_config_defaults_resolve(self):
        tc = TrainingConfig(betas=[0.9, 0.999]).resolve()
        assert tc.betas == (0.9, 0.999)
        dc = DataConfig(synthetic_enabled=True, synthetic_vocab_size=512).resolve()
        assert dc.vocab_size == 512
        assert dc.stride == dc.context_length


def test_load_experiment_config_supports_experiment_table_and_arch_sync(tmp_path):
    path = tmp_path / "experiment.toml"
    path.write_text(
        '[experiment]\nexperiment_name = "mini"\narchitecture = "pure_mamba"\n'
        '[model]\nd_model = 64\nn_layer = 2\nn_head = 4\n',
        encoding="utf-8",
    )
    config = load_experiment_config(path)
    assert config.experiment_name == "mini"
    assert config.architecture == config.model.architecture == "pure_mamba"


def test_architecture_override_updates_model_architecture():
    config = load_experiment_config(None, ["architecture=pure_mamba"])
    assert config.architecture == config.model.architecture == "pure_mamba"


def test_unknown_top_level_config_field_is_rejected(tmp_path):
    path = tmp_path / "bad_top.toml"
    path.write_text("not_a_real_setting = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_experiment_config(path)


def test_model_specific_dimension_validation():
    with pytest.raises(ValueError, match="deltanet_heads"):
        ModelConfig(
            architecture="deltanet_gqa_mamba", d_model=128,
            deltanet_heads=4, deltanet_head_dim=24,
        )
    with pytest.raises(ValueError, match="retnet_heads"):
        ModelConfig(architecture="retnet_mamba", d_model=128, retnet_heads=3)


def test_nan_training_values_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        TrainingConfig(learning_rate=float("nan")).resolve()


def test_dataset_metadata_accepts_optional_missing_test_split(tmp_path):
    import json

    from jamshid_lab.data.u13_dataset import validate_dataset_metadata

    splits = {
        "train": {"total_tokens": 100},
        "validation": {"total_tokens": 40},
    }
    verification_splits = {
        name: {"verified": True, "sha256_matches": True, "tokens": info["total_tokens"]}
        for name, info in splits.items()
    }
    manifest = {
        "format": "jamshid-u13-bitpacked-v1",
        "storage": {"bit_width": 13},
        "tokenizer": {"vocab_size": 32, "eos_id": 31},
        "splits": splits,
    }
    verification = {"verified": True, "splits": verification_splits}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "verification_report.json").write_text(
        json.dumps(verification), encoding="utf-8"
    )

    loaded_manifest, loaded_verification = validate_dataset_metadata(
        tmp_path, vocab_size=32, eos_id=31
    )
    assert set(loaded_manifest["splits"]) == {"train", "validation"}
    assert loaded_verification["verified"] is True
