"""Fast pilot training to detect broken forward/gradient/data/config paths.

Uses the same model construction, data pipeline and Trainer as full training.
By default it uses the synthetic smoke corpus so it needs no dataset/tokenizer.

Examples::

    python scripts/pilot.py --models all --steps 5
    python scripts/pilot.py --models model_h --steps 10 --device cpu

With the real corpus and tokenizer::

    python scripts/pilot.py --models model_a --no-synthetic \
        --dataset-dir data/tokenized --tokenizer tokenizer/models/Jamshid_v0.0.2_8k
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
    parser.add_argument("--models", default="all", help="Model ids (comma separated) or 'all'")
    parser.add_argument("--steps", type=int, default=10, help="Pilot optimizer steps")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--synthetic", dest="synthetic", action="store_true", default=True)
    parser.add_argument("--no-synthetic", dest="synthetic", action="store_false")
    parser.add_argument("--synthetic-vocab-size", type=int, default=256)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--train-data", default=None)
    parser.add_argument("--validation-data", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set or [])
    if args.synthetic:
        overrides.extend([
            f"data.synthetic_vocab_size={args.synthetic_vocab_size}",
            f"model.vocab_size={args.synthetic_vocab_size}",
            f"data.synthetic_seq_len={args.sequence_length}",
            f"model.context_length={args.sequence_length}",
            f"model.n_positions={args.sequence_length}",
            f"data.context_length={args.sequence_length}",
        ])
    else:
        if args.dataset_dir:
            overrides.append(f"data.dataset_dir={args.dataset_dir}")
        if args.train_data:
            overrides.append(f"data.train_data={args.train_data}")
        if args.validation_data:
            overrides.append(f"data.validation_data={args.validation_data}")
        if args.tokenizer:
            overrides.append(f"data.tokenizer_path={args.tokenizer}")
        overrides.extend([
            f"model.context_length={args.sequence_length}",
            f"model.n_positions={args.sequence_length}",
            f"data.context_length={args.sequence_length}",
        ])
    overrides.extend([
        f"data.train_batch_size={args.batch_size}",
        f"data.eval_batch_size={args.batch_size}",
    ])
    eval_every = args.eval_every if args.eval_every is not None else max(1, args.steps)
    tag = args.tag or f"pilot_{utc_stamp()}"
    log = get_logger("lab.scripts.pilot")
    payload = run_training_comparison(
        args.models,
        preset="smoke" if args.synthetic else "pilot",
        max_steps=args.steps,
        eval_every=eval_every,
        eval_batches=args.eval_batches,
        ckpt_interval=args.steps,
        overrides=overrides,
        output_root=Path(args.output_root) if args.output_root else None,
        run_tag=tag,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        log=log,
    )
    print(f"Pilot finished: {payload['completed']} completed, {payload['failed']} failed")
    print(f"Results: {payload['output_dir']}")


if __name__ == "__main__":
    main()
