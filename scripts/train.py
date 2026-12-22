"""Run a training experiment.

Examples
--------
Pilot on the real corpus::

    python scripts/train.py --arch baseline --preset pilot

Synthetic smoke run for one architecture::

    python scripts/train.py --arch pure_mamba --preset smoke

From an explicit experiment config with overrides::

    python scripts/train.py --config configs/experiments/pilot_baseline.toml \
        --set training.max_steps=50 --set model.dropout=0.0
"""

from __future__ import annotations

import argparse
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402  (path must be set before jamshid_lab imports)

from jamshid_lab.config import (  # noqa: E402
    ConfigError,
    ExperimentConfig,
    load_experiment_config,
    write_config_snapshot,
)
from jamshid_lab.data import build_dataloaders  # noqa: E402
from jamshid_lab.models import (
    available_architectures,
    count_trainable_parameters,
    create_model,
    get_architecture_info,
)  # noqa: E402
from jamshid_lab.training import Trainer  # noqa: E402
from jamshid_lab.utils import get_logger, set_seed, write_json_atomic  # noqa: E402

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = LAB_ROOT / "experiments"


def _load_toml_section(path: Path, section: str) -> dict:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return data.get(section, {})


def build_config(args) -> ExperimentConfig:
    overrides = list(args.set or [])

    if args.config:
        return load_experiment_config(args.config, overrides)

    if not args.arch:
        raise SystemExit("Either --config or --arch is required.")
    if args.arch not in available_architectures():
        raise SystemExit(
            f"Unknown architecture {args.arch!r}. "
            f"Available: {', '.join(available_architectures())}"
        )

    arch_toml = LAB_ROOT / "configs" / "architectures" / f"{args.arch}.toml"
    if not arch_toml.exists():
        raise SystemExit(f"Missing architecture config: {arch_toml}")

    preset = args.preset or "pilot"
    preset_toml = LAB_ROOT / "configs" / "training" / f"{preset}.toml"
    if not preset_toml.exists():
        raise SystemExit(f"Unknown training preset {preset!r}: {preset_toml}")

    with arch_toml.open("rb") as handle:
        arch_data = tomllib.load(handle)
    with preset_toml.open("rb") as handle:
        preset_data = tomllib.load(handle)

    # Merge: defaults <- architecture [model] <- preset [training]/[data] <- overrides.
    experiment_name = args.name or f"{preset}_{args.arch}"
    merged_overrides = []
    for key, value in arch_data.get("model", {}).items():
        merged_overrides.append(f"model.{key}={_format_override(value)}")
    if "architecture" in arch_data:
        merged_overrides.append(f"architecture={arch_data['architecture']}")
    if "notes" in arch_data:
        merged_overrides.append(f"notes={arch_data['notes']}")
    for key, value in preset_data.get("training", {}).items():
        merged_overrides.append(f"training.{key}={_format_override(value)}")
    for key, value in preset_data.get("data", {}).items():
        merged_overrides.append(f"data.{key}={_format_override(value)}")
    if "data" in preset_data and "context_length" not in preset_data["data"]:
        merged_overrides.append("data.context_length=512")

    # Synthetic smoke mode: align the model vocabulary / context with the
    # synthetic generator so the tiny corpus is self-consistent.
    preset_data_cfg = preset_data.get("data", {})
    if preset_data_cfg.get("synthetic_enabled"):
        syn_vocab = preset_data_cfg.get("synthetic_vocab_size", 1024)
        syn_len = preset_data_cfg.get("synthetic_seq_len", 128)
        merged_overrides.append(f"model.vocab_size={syn_vocab}")
        merged_overrides.append(f"model.context_length={syn_len}")
        if "context_length" not in preset_data_cfg:
            merged_overrides.append(f"data.context_length={syn_len}")

    merged_overrides.extend(overrides)
    merged_overrides.append(f"experiment_name={experiment_name}")
    return load_experiment_config(None, merged_overrides)


def _format_override(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ",".join(str(v) for v in value) + "]"
    if isinstance(value, str):
        return value
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Experiment TOML path")
    parser.add_argument("--arch", help="Architecture registry key")
    parser.add_argument("--preset", default=None,
                        help="Training preset name (configs/training/<preset>.toml)")
    parser.add_argument("--name", default=None, help="Experiment name override")
    parser.add_argument("--set", action="append", default=[],
                        help="Config override, e.g. --set training.max_steps=50")
    parser.add_argument("--output-root", default=None,
                        help="Override output directory (defaults to config.output_root or ./experiments)")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Allow pickle loading for a checkpoint from a source you trust")
    args = parser.parse_args()

    try:
        config = build_config(args)
    except ConfigError as exc:
        raise SystemExit(f"Configuration error: {exc}")

    info = get_architecture_info(config.architecture)
    output_root = args.output_root or config.output_root or str(DEFAULT_OUTPUT_ROOT)
    run_dir = Path(output_root).expanduser() / config.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger(f"jamshid_lab.scripts.train.{config.experiment_name}",
                     run_dir / "script.log")
    log.info(
        "Architecture %s (%s) | composition: %s", config.architecture,
        info.title, info.composition,
    )

    write_config_snapshot(config, run_dir / "config_snapshot.json")

    # Seed before model construction: initial weights must be reproducible.
    set_seed(config.training.seed)
    model = create_model(config.model)
    params = count_trainable_parameters(model)
    log.info("Trainable parameters: %s", f"{params:,}")
    write_json_atomic(
        {"trainable_parameters": params,
         "composition": info.composition,
         "references": info.references,
         "timestamp_utc": datetime.now(timezone.utc).isoformat()},
        run_dir / "model_metadata.json",
    )

    loaders = build_dataloaders(config.data, context_length=config.model.context_length)
    log.info(
        "Data ready: %s",
        ", ".join(f"{split}={len(loader)} batches" for split, loader in loaders.items()),
    )

    trainer = Trainer(
        config, model, loaders, run_dir,
        trusted_checkpoints=args.trust_checkpoint,
    )
    trainer.maybe_resume()
    summary = trainer.train()
    log.info("Done. best_val_loss=%s", summary["training"]["best_validation_loss"])


if __name__ == "__main__":
    main()
