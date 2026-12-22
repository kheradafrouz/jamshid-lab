"""Shared experiment construction and execution helpers.

Used by scripts/train.py, scripts/pilot.py, scripts/benchmark_training.py and
scripts/run_experiments.py so all entry points share the same config merge,
model construction, data pipeline, trainer and metadata recording.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Iterable

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from core.config import (
    BenchmarkConfig,
    CheckpointConfig,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    TrainingConfig,
    find_model_file,
    load_experiment_config,
    load_model_config,
    load_model_config_by_id,
)
from core.config.loading import _apply_override, _coerce_scalar, parse_override
from core.experiment import ExperimentManager
from core.model_factory import create_model, model_metadata
from data import build_dataloaders
from training.engine import Trainer
from utilities import get_logger, set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRESET_DIR = REPO_ROOT / "configs" / "training"
DEFAULT_EXPERIMENTS_ROOT = REPO_ROOT / "results" / "experiments"


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _preset_sections(preset: str | None) -> dict[str, dict[str, Any]]:
    if not preset:
        return {}
    path = Path(preset)
    if not path.is_file():
        path = DEFAULT_PRESET_DIR / f"{preset}.toml"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in DEFAULT_PRESET_DIR.glob("*.toml")))
        raise ValueError(f"Unknown training preset {preset!r}. Available: {available}")
    data = _read_toml(path)
    return {key: value for key, value in data.items() if isinstance(value, dict)}


def build_experiment_config(
    model: str | Path | None = None,
    *,
    experiment_config: str | Path | None = None,
    preset: str | None = "pilot",
    overrides: Iterable[str] = (),
    experiment_name: str | None = None,
    output_root: str | None = None,
) -> tuple[ExperimentConfig, Path | None]:
    """Build a resolved ExperimentConfig from model file/id + preset + overrides.

    Returns ``(config, source_toml_path)``. An explicit experiment TOML is
    loaded directly (overrides applied afterwards); a model TOML/id is merged
    with the selected training preset.
    """
    if experiment_config is not None:
        source = Path(experiment_config)
        config = load_experiment_config(source, ())
        if experiment_name:
            config.experiment_name = experiment_name
        if output_root:
            config.output_root = output_root
        for pair in overrides:
            path, value = parse_override(pair)
            _apply_override(config, path, value)
        return config.resolve(), source

    if model is None:
        raise ValueError("A model configuration (path or id) is required")
    source: Path | None = None
    model_arg = str(model)
    if Path(model_arg).suffix == ".toml" and Path(model_arg).is_file():
        source = Path(model_arg).resolve()
        model_config = load_model_config(source).to_dict()
        # Re-load without auto resolution side effects for reconstruction.
        model_config = dict(model_config)
    else:
        source = find_model_file(model_arg)
        model_config = load_model_config(source).to_dict()

    sections = _preset_sections(preset)
    data_values = dict(sections.get("data", {}))
    training_values = dict(sections.get("training", {}))
    eval_values = dict(sections.get("eval", {}))
    bench_values = dict(sections.get("benchmarking", {}))
    ckpt_values = dict(sections.get("checkpointing", {}))
    experiment_section = sections.get("experiment", {})

    if "betas" in training_values:
        training_values["betas"] = tuple(training_values["betas"])
    if "batch_sizes" in bench_values:
        bench_values["batch_sizes"] = list(bench_values["batch_sizes"])
    if "sequence_lengths" in bench_values:
        bench_values["sequence_lengths"] = list(bench_values["sequence_lengths"])

    # Synthetic presets must be self-consistent with model vocab/context.
    if data_values.get("synthetic_enabled"):
        syn_vocab = int(data_values.get("synthetic_vocab_size", 1024))
        syn_len = int(data_values.get("synthetic_seq_len", 128))
        model_config["vocab_size"] = syn_vocab
        model_config["context_length"] = syn_len
        data_values.setdefault("context_length", syn_len)
        training_values.setdefault("warmup_steps", 10)

    from core.config import ModelConfig

    model_arch = model_config.get("architecture", "baseline")
    config = ExperimentConfig(
        experiment_name=experiment_name or experiment_section.get("experiment_name")
        or f"exp_{model_arch}",
        architecture=model_arch,
        notes=experiment_section.get("notes", ""),
        output_root=output_root or experiment_section.get("output_root", ""),
        model=ModelConfig(**{
            k: v for k, v in model_config.items()
            if k in {f.name for f in dataclasses.fields(ModelConfig)}
        }),
        data=DataConfig(**{k: v for k, v in data_values.items()
                           if k in {f.name for f in dataclasses.fields(DataConfig)}}),
        training=TrainingConfig(**{k: v for k, v in training_values.items()
                                   if k in {f.name for f in dataclasses.fields(TrainingConfig)}}),
        eval=EvalConfig(**{k: v for k, v in eval_values.items()
                           if k in {f.name for f in dataclasses.fields(EvalConfig)}}),
        benchmarking=BenchmarkConfig(**{k: v for k, v in bench_values.items()
                                        if k in {f.name for f in dataclasses.fields(BenchmarkConfig)}}),
        checkpointing=CheckpointConfig(**{k: v for k, v in ckpt_values.items()
                                          if k in {f.name for f in dataclasses.fields(CheckpointConfig)}}),
    )
    config.model.resolve()
    config.model.validate()
    if experiment_name:
        config.experiment_name = experiment_name
    for pair in overrides:
        path, value = parse_override(pair)
        _apply_override(config, path, value)
    config.resolve()
    return config, source


def run_training_experiment(
    config: ExperimentConfig,
    run_dir: str | Path,
    *,
    source_toml: str | Path | None = None,
    trusted_checkpoints: bool = False,
    logger_name: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct model/data/trainer, run (or resume) training and save metadata."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manager = ExperimentManager(run_dir)
    log = get_logger(logger_name or f"train.{config.experiment_name}",
                     run_dir / "script.log")
    manager.write_resolved_config(config, source_toml)

    set_seed(config.training.seed)
    model = create_model(config.model)
    metadata = model_metadata(model, config.model)
    manager.write_model_metadata(metadata)
    log.info(
        "Architecture %s (%s) | total params %s | trainable %s | composition %s",
        metadata["architecture"], metadata["title"],
        f"{metadata['total_parameters']:,}", f"{metadata['trainable_parameters']:,}",
        metadata["layer_composition"],
    )

    loaders = build_dataloaders(config.data, context_length=config.model.context_length)
    log.info(
        "Data ready: %s",
        ", ".join(f"{split}={len(loader)} batches" for split, loader in loaders.items()),
    )
    if config.data.tokenizer_path:
        from tokenization import load_tokenizer

        tokenizer = load_tokenizer(config.data.tokenizer_path)
        if int(tokenizer.vocab_size) != int(config.model.vocab_size):
            raise ValueError(
                f"Tokenizer vocab size ({tokenizer.vocab_size}) does not match "
                f"model vocab size ({config.model.vocab_size})"
            )
        log.info("Tokenizer verified at %s (vocab=%d)", config.data.tokenizer_path,
                 tokenizer.vocab_size)

    trainer = Trainer(config, model, loaders, run_dir,
                      trusted_checkpoints=trusted_checkpoints)
    if config.checkpointing.resume:
        trainer.maybe_resume()
    summary = trainer.train()
    summary.setdefault("model_metadata", metadata)
    summary.setdefault("resolved_config", config.to_dict())
    manager.write_summary(summary)
    _write_training_report(manager, summary, metadata)
    log.info("Done. best_val_loss=%s", summary["training"].get("best_validation_loss"))
    return summary, metadata


def _write_training_report(manager: ExperimentManager, summary: dict[str, Any],
                           metadata: dict[str, Any]) -> None:
    training = summary.get("training", {})
    lines = [
        f"# Experiment report — {summary.get('experiment_name')}",
        "",
        f"- Architecture: `{summary.get('architecture')}` ({metadata.get('title')})",
        f"- Composition: {metadata.get('layer_composition')}",
        f"- Total parameters: {metadata.get('total_parameters'):,}",
        f"- Trainable parameters: {metadata.get('trainable_parameters'):,}",
        f"- Global steps: {training.get('global_steps')}",
        f"- Optimizer steps: {training.get('optimizer_steps')}",
        f"- Tokens seen: {training.get('tokens_seen')}",
        f"- Best validation loss: {training.get('best_validation_loss')}",
        f"- Last validation loss: {training.get('last_validation_loss')}",
        f"- Elapsed seconds: {training.get('elapsed_seconds')}",
        f"- Precision / device: {training.get('precision')} / {summary.get('hardware', {}).get('device')}",
        f"- Git commit: `{summary.get('environment', {}).get('git_commit')}`",
        "",
        "Metrics are in `metrics.jsonl`; checkpoints are `latest.pt` and `best.pt`; "
        "the resolved configuration is in `resolved_config.json` and `config.toml`.",
    ]
    manager.write_report("report.md", "\n".join(lines) + "\n")


__all__ = [
    "DEFAULT_EXPERIMENTS_ROOT",
    "build_experiment_config",
    "run_training_experiment",
]
