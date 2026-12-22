"""TOML configuration loading, command-line overrides and snapshots.

Experiment TOML files have the schema::

    experiment_name = "pilot_baseline"
    architecture    = "baseline"          # registry key
    notes           = "optional free text"

    [model]
    d_model = 256
    n_layer = 12
    # ... any ModelConfig field

    [data]
    dataset_dir = "data/tokenized"
    train_batch_size = 24

    [training]
    max_steps = 1000
    learning_rate = 3e-4

    [eval]
    generation_prompt = "something"

Only non-default fields need to be present; every field falls back to the
dataclass defaults. Unknown fields are rejected (fail fast on typos).

Command-line overrides use dot paths, e.g. ``--set training.max_steps=50
--set model.dropout=0.0``.
"""

from __future__ import annotations

import json
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    import tomli as tomllib
from pathlib import Path
from typing import Any, Iterable

from .base import (
    BenchmarkConfig,
    CheckpointConfig,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
)

_SECTION_MAP = {
    "model": ModelConfig,
    "data": DataConfig,
    "training": TrainingConfig,
    "eval": EvalConfig,
    "benchmarking": BenchmarkConfig,
    "checkpointing": CheckpointConfig,
}

_TOP_LEVEL_FIELDS = {"experiment_name", "architecture", "notes", "output_root"}
# Descriptive metadata accepted in model TOML files (not experiment fields).
_MODEL_FILE_METADATA = {"id", "description", "family", "extends", "status"}


class ConfigError(ValueError):
    """Raised for malformed configuration files or overrides."""


def _coerce_scalar(raw: str) -> Any:
    text = raw.strip()
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if text.lower() in ("none", "null"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text.startswith("[") and text.endswith("]"):
        body = text[1:-1].strip()
        if not body:
            return []
        return [_coerce_scalar(part) for part in body.split(",")]
    return text.strip("\"'")


def parse_override(pair: str) -> tuple[list[str], Any]:
    """Parse ``training.max_steps=50`` into (path, value).

    Top-level experiment fields may omit the ``experiment.`` prefix
    (e.g. ``architecture=mamba_gqa``).
    """
    if "=" not in pair:
        raise ConfigError(
            f"Override {pair!r} must look like 'section.field=value'"
        )
    path_text, value_text = pair.split("=", 1)
    path = [part for part in path_text.strip().split(".") if part]
    if len(path) == 1:
        if path[0] in ("experiment_name", "architecture", "notes", "output_root"):
            return ["experiment", path[0]], _coerce_scalar(value_text)
        raise ConfigError(
            f"Override {pair!r} must include a section, e.g. 'training.max_steps=50'"
        )
    if len(path) < 2:
        raise ConfigError(f"Invalid override: {pair!r}")
    return path, _coerce_scalar(value_text)


def _apply_override(config: ExperimentConfig, path: list[str], value: Any) -> None:
    section_name, field_name = path[0], path[1]
    if section_name == "experiment":
        if len(path) != 2 or field_name not in {
            "experiment_name", "architecture", "notes", "output_root"
        }:
            raise ConfigError(f"Unknown experiment field path: {'.'.join(path)}")
        setattr(config, field_name, value)
        if field_name == "architecture":
            config.model.architecture = value
        return
    if section_name not in _SECTION_MAP:
        raise ConfigError(
            f"Unknown config section {section_name!r}; "
            f"expected one of experiment/{', '.join(_SECTION_MAP)}"
        )
    section = getattr(config, section_name)
    if not hasattr(section, field_name):
        raise ConfigError(
            f"Unknown field {field_name!r} in section {section_name!r}"
        )
    if len(path) != 2:
        raise ConfigError(f"Nested override paths are not supported: {'.'.join(path)}")
    current = getattr(section, field_name)
    if isinstance(current, (list, tuple)) and not isinstance(value, (list, tuple)):
        value = [value]
    setattr(section, field_name, value)
    if section_name == "model" and field_name == "architecture":
        config.architecture = value


def load_experiment_config(
    toml_path: str | Path | None = None,
    overrides: Iterable[str] = (),
) -> ExperimentConfig:
    """Load an experiment config from TOML, then apply CLI overrides."""
    config = ExperimentConfig()

    if toml_path is not None:
        path = Path(toml_path)
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        with path.open("rb") as handle:
            raw = tomllib.load(handle)

        allowed_top = {*_TOP_LEVEL_FIELDS, *_MODEL_FILE_METADATA,
                       "experiment", *_SECTION_MAP.keys()}
        unknown_top = set(raw) - allowed_top
        if unknown_top:
            raise ConfigError(f"Unknown top-level fields {sorted(unknown_top)} in {path.name}")

        experiment = raw.get("experiment", {})
        if not isinstance(experiment, dict):
            raise ConfigError("[experiment] must be a TOML table")
        allowed_experiment = set(_TOP_LEVEL_FIELDS)
        unknown_experiment = set(experiment) - allowed_experiment
        if unknown_experiment:
            raise ConfigError(f"Unknown [experiment] fields: {sorted(unknown_experiment)}")
        for key in allowed_experiment:
            if key in raw:
                setattr(config, key, raw[key])
            if key in experiment:
                setattr(config, key, experiment[key])

        for section, cls in _SECTION_MAP.items():
            if section in raw:
                values = raw[section]
                if not isinstance(values, dict):
                    raise ConfigError(f"[{section}] must be a TOML table")
                import dataclasses

                allowed = {f.name for f in dataclasses.fields(cls)}
                unknown = set(values) - allowed
                if unknown:
                    raise ConfigError(
                        f"Unknown fields {sorted(unknown)} in [{section}] "
                        f"of {path.name}"
                    )
                values = dict(values)
                if section == "training" and "betas" in values:
                    values["betas"] = tuple(values["betas"])
                setattr(config, section, cls(**values))

        # A top-level architecture is the canonical shorthand when the model
        # table does not explicitly specify one.
        model_table = raw.get("model", {})
        if "architecture" in raw and "architecture" not in model_table:
            config.model.architecture = config.architecture
        if "architecture" in experiment and "architecture" not in model_table:
            config.model.architecture = config.architecture

    for pair in overrides:
        path_list, value = parse_override(pair)
        _apply_override(config, path_list, value)

    try:
        return config.resolve()
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc


def config_snapshot(config: ExperimentConfig) -> dict[str, Any]:
    """A JSON-serializable snapshot of the full resolved configuration."""
    return config.to_dict()


def write_config_snapshot(config: ExperimentConfig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config_snapshot(config), handle, indent=2)
    return path
