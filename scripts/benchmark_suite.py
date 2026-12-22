"""Full benchmark suite: performance benchmarks plus optional training runs.

Examples::

    python scripts/benchmark_suite.py --models all --batch-sizes 4 --sequence-lengths 128
    python scripts/benchmark_suite.py --models base,model_g --with-training --steps 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from benchmarking import run_benchmark_suite  # noqa: E402
from core.experiment import utc_stamp  # noqa: E402
from training.compare import run_training_comparison  # noqa: E402
from utilities import get_logger  # noqa: E402


def _ints(text: str) -> list[int]:
    return [int(part.strip()) for part in str(text).split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="all")
    parser.add_argument("--batch-sizes", default="4")
    parser.add_argument("--sequence-lengths", default="128")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--with-training", action="store_true",
                        help="Also run equal-setup synthetic training comparison")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()

    log = get_logger("lab.scripts.benchmark_suite")
    payload = run_benchmark_suite(
        args.models,
        batch_sizes=_ints(args.batch_sizes),
        sequence_lengths=_ints(args.sequence_lengths),
        warmup_iterations=args.warmup,
        measurement_iterations=args.iterations,
        repetitions=args.repetitions,
        device=args.device,
        precision=args.precision,
        seed=args.seed,
        log=log,
    )
    print(f"Performance benchmark results: {payload['output_dir']}")

    if args.with_training:
        train_payload = run_training_comparison(
            args.models,
            preset="smoke",
            max_steps=args.steps,
            eval_every=args.eval_every or max(1, args.steps),
            eval_batches=args.eval_batches,
            ckpt_interval=args.steps,
            output_root=Path(args.output_root) if args.output_root else None,
            run_tag=f"suite_training_{utc_stamp()}",
            seed=args.seed,
            device=args.device,
            precision=args.precision,
            log=log,
        )
        print(f"Training comparison results: {train_payload['output_dir']}")


if __name__ == "__main__":
    main()
