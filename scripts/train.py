"""Train any registered model from a TOML configuration.

Examples
--------
Train Model A from its model TOML on a tokenized u13 dataset::

    python scripts/train.py --config configs/models/model_a.toml \
        --train-data data/tokenized/train.u13 \
        --validation-data data/tokenized/validation.u13 \
        --tokenizer tokenizer/models/Jamshid_v0.0.2_8k \
        --max-steps 1500 --eval-every 250

Synthetic smoke run using the shared smoke preset::

    python scripts/train.py --model model_h --preset smoke \
        --set training.max_steps=5

Experiment TOML (model + data + training sections) with overrides::

    python scripts/train.py --config configs/experiments/pilot_model_a.toml \
        --set training.max_steps=50
"""

from __future__ import annotations

import argparse
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from core.config import ConfigError  # noqa: E402
from core.experiment import make_experiment_id  # noqa: E402
from training.runner import (  # noqa: E402
    DEFAULT_EXPERIMENTS_ROOT,
    build_experiment_config,
    run_training_experiment,
)
from utilities import get_logger  # noqa: E402


def _looks_like_experiment_toml(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    sections = {"data", "training", "eval", "benchmarking", "checkpointing", "experiment"}
    return bool(set(data) & sections)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", help="Model or experiment TOML path")
    parser.add_argument("--model", help="Model id (base, model_a .. model_h) or architecture key")
    parser.add_argument("--arch", help="Alias for --model (architecture key)")
    parser.add_argument("--preset", default=None,
                        help="Training preset in configs/training (pilot, smoke). Default: pilot")
    parser.add_argument("--train-data", default=None, help="Tokenized train split (.u13)")
    parser.add_argument("--validation-data", default=None, help="Tokenized validation split (.u13)")
    parser.add_argument("--dataset-dir", default=None, help="Tokenized dataset directory with manifest")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer model directory")
    parser.add_argument("--output-dir", default=None, help="Exact experiment output directory")
    parser.add_argument("--output-root", default=None, help="Parent output directory")
    parser.add_argument("--name", default=None, help="Experiment name / run id")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None, help="Validation interval in steps")
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--precision", default=None, help="auto, fp32, fp16 or bf16")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from latest.pt")
    parser.add_argument("--set", action="append", default=[], help="Config override key=value")
    parser.add_argument("--trust-checkpoint", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_source = args.config or args.model or args.arch
    if not model_source:
        raise SystemExit("Provide --config, --model or --arch.")

    overrides = list(args.set or [])
    if args.train_data:
        overrides.append(f"data.train_data={args.train_data}")
    if args.validation_data:
        overrides.append(f"data.validation_data={args.validation_data}")
    if args.dataset_dir:
        overrides.append(f"data.dataset_dir={args.dataset_dir}")
    if args.tokenizer:
        overrides.append(f"data.tokenizer_path={args.tokenizer}")
    if args.max_steps is not None:
        overrides.append(f"training.max_steps={args.max_steps}")
    if args.max_tokens is not None:
        overrides.append(f"training.max_tokens={args.max_tokens}")
    if args.eval_every is not None:
        overrides.append(f"training.val_interval={args.eval_every}")
    if args.eval_batches is not None:
        overrides.append(f"training.val_batches={args.eval_batches}")
    if args.batch_size is not None:
        overrides.append(f"data.train_batch_size={args.batch_size}")
        overrides.append(f"data.eval_batch_size={args.batch_size}")
    if args.grad_accum is not None:
        overrides.append(f"training.grad_accum_steps={args.grad_accum}")
    if args.sequence_length is not None:
        overrides.append(f"model.context_length={args.sequence_length}")
        overrides.append(f"model.n_positions={args.sequence_length}")
        overrides.append(f"data.context_length={args.sequence_length}")
    if args.lr is not None:
        overrides.append(f"training.learning_rate={args.lr}")
    if args.weight_decay is not None:
        overrides.append(f"training.weight_decay={args.weight_decay}")
    if args.seed is not None:
        overrides.append(f"training.seed={args.seed}")
        overrides.append(f"data.seed={args.seed}")
    if args.device:
        overrides.append(f"training.device={args.device}")
    if args.precision:
        overrides.append(f"training.precision={args.precision}")
    if args.no_resume:
        overrides.append("checkpointing.resume=false")

    try:
        source_path = Path(model_source)
        if (
            source_path.suffix == ".toml" and source_path.is_file()
            and _looks_like_experiment_toml(source_path)
        ):
            config, source = build_experiment_config(
                experiment_config=source_path, overrides=overrides,
                experiment_name=args.name, output_root=args.output_root,
            )
            if not args.name:
                config.experiment_name = make_experiment_id(source.stem)
        else:
            config, source = build_experiment_config(
                model=model_source, preset=args.preset or "pilot",
                overrides=overrides, experiment_name=args.name,
            )
            if not args.name:
                stem = source.stem if source else config.architecture
                config.experiment_name = make_experiment_id(stem)
    except (ConfigError, ValueError) as exc:
        raise SystemExit(f"Configuration error: {exc}")

    output_root = Path(args.output_root) if args.output_root else DEFAULT_EXPERIMENTS_ROOT
    run_dir = Path(args.output_dir) if args.output_dir else output_root / config.experiment_name
    log = get_logger("lab.scripts.train")
    log.info("Experiment %s | model config %s | output %s",
             config.experiment_name, source, run_dir)
    summary, _ = run_training_experiment(
        config, run_dir, source_toml=source,
        trusted_checkpoints=args.trust_checkpoint,
    )
    print(f"Experiment: {config.experiment_name}")
    print(f"Output:     {run_dir}")
    print(f"Best val loss: {summary['training'].get('best_validation_loss')}")


if __name__ == "__main__":
    main()
