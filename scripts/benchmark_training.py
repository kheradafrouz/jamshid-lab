"""Run the same real training experiment for several architectures.

Every selected model uses the same dataset/tokenizer, sequence length, batch
size, optimizer settings, evaluation procedure and step/token budget. GPU-heavy
runs execute sequentially. Outputs JSON, CSV, Markdown and charts from real
metric files.

Examples::

    # synthetic smoke comparison (no dataset required)
    python scripts/benchmark_training.py --models all --steps 20

    # real corpus
    python scripts/benchmark_training.py --models base,model_a,model_g \
        --train-data data/tokenized/train.u13 \
        --validation-data data/tokenized/validation.u13 \
        --tokenizer tokenizer/models/Jamshid_v0.0.2_8k \
        --max-steps 1500 --eval-every 250
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from core.experiment import utc_stamp  # noqa: E402
from training.compare import run_training_comparison  # noqa: E402
from utilities import get_logger  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="base",
                        help="Model ids comma separated or 'all'")
    parser.add_argument("--model", default=None)
    parser.add_argument("--arch", default=None)
    parser.add_argument("--preset", default=None, choices=[None, "smoke", "pilot"])
    parser.add_argument("--train-data", default=None)
    parser.add_argument("--validation-data", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-steps", "--steps", dest="max_steps", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--ckpt-interval", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()

    selection = args.model or args.arch or args.models
    real_data = bool(args.train_data or args.validation_data or args.dataset_dir)
    preset = args.preset or ("pilot" if real_data else "smoke")
    eval_every = args.eval_every if args.eval_every is not None else max(1, args.max_steps // 2)
    ckpt_interval = args.ckpt_interval if args.ckpt_interval is not None else eval_every

    overrides = list(args.set or [])
    if args.train_data:
        overrides.append(f"data.train_data={args.train_data}")
    if args.validation_data:
        overrides.append(f"data.validation_data={args.validation_data}")
    if args.dataset_dir:
        overrides.append(f"data.dataset_dir={args.dataset_dir}")
    if args.tokenizer:
        overrides.append(f"data.tokenizer_path={args.tokenizer}")
    if args.max_tokens is not None:
        overrides.append(f"training.max_tokens={args.max_tokens}")
    if args.batch_size is not None:
        overrides.append(f"data.train_batch_size={args.batch_size}")
        overrides.append(f"data.eval_batch_size={args.batch_size}")
    if args.sequence_length is not None:
        overrides.append(f"model.context_length={args.sequence_length}")
        overrides.append(f"model.n_positions={args.sequence_length}")
        overrides.append(f"data.context_length={args.sequence_length}")
    if args.lr is not None:
        overrides.append(f"training.learning_rate={args.lr}")

    log = get_logger("lab.scripts.benchmark_training")
    payload = run_training_comparison(
        selection,
        preset=preset,
        max_steps=args.max_steps,
        eval_every=eval_every,
        eval_batches=args.eval_batches,
        ckpt_interval=ckpt_interval,
        overrides=overrides,
        output_root=Path(args.output_root) if args.output_root else None,
        run_tag=args.run_tag or f"training_compare_{utc_stamp()}",
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        trusted_checkpoints=args.trust_checkpoint,
        log=log,
    )
    print(f"\nTraining comparison finished: {payload['completed']} completed, {payload['failed']} failed")
    print(f"Results: {payload['output_dir']}")
    print("Files: comparison_results.json, comparison_results.csv, comparison_report.md, charts/")
    if payload["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
