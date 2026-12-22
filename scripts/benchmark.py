"""Benchmark performance of one, several or all architectures.

Examples::

    python scripts/benchmark.py --models model_a --batch-sizes 4 --sequence-lengths 128
    python scripts/benchmark.py --models all --batch-sizes 2,4 --sequence-lengths 64,128
    python scripts/benchmark.py --models base,model_g,model_h --iterations 3 --repetitions 2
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

from benchmarking import run_benchmark_suite  # noqa: E402
from utilities import get_logger  # noqa: E402


def _int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in str(text).split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="all",
                        help="Model ids comma separated (base,model_a,...), architecture keys, or 'all'")
    parser.add_argument("--model", default=None, help="Single model alias for --models")
    parser.add_argument("--arch", default=None, help="Architecture key alias for --models")
    parser.add_argument("--config", default=None,
                        help="Benchmark TOML (configs/benchmarks/*.toml)")
    parser.add_argument("--batch-sizes", default=None, help="Comma separated batch sizes")
    parser.add_argument("--sequence-lengths", default=None, help="Comma separated sequence lengths")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    parser.add_argument("--iterations", type=int, default=None, help="Measurement iterations")
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", default=None,
                        help="Parent directory for benchmark runs (default results/benchmarks)")
    args = parser.parse_args()

    cfg = {}
    if args.config:
        with Path(args.config).open("rb") as handle:
            cfg = tomllib.load(handle).get("benchmarking", {})
    batch_sizes = (
        _int_list(args.batch_sizes) if args.batch_sizes is not None
        else list(cfg.get("batch_sizes", [4]))
    )
    sequence_lengths = (
        _int_list(args.sequence_lengths) if args.sequence_lengths is not None
        else list(cfg.get("sequence_lengths", [128]))
    )
    warmup = args.warmup if args.warmup is not None else int(cfg.get("warmup_iterations", 2))
    iterations = (
        args.iterations if args.iterations is not None
        else int(cfg.get("measurement_iterations", 5))
    )
    repetitions = (
        args.repetitions if args.repetitions is not None
        else int(cfg.get("repetitions", 1))
    )
    device = args.device or cfg.get("device", "auto")
    precision = args.precision or cfg.get("precision", "auto")

    selection = args.model or args.arch or args.models
    log = get_logger("lab.scripts.benchmark")
    payload = run_benchmark_suite(
        selection,
        batch_sizes=batch_sizes,
        sequence_lengths=sequence_lengths,
        warmup_iterations=warmup,
        measurement_iterations=iterations,
        repetitions=repetitions,
        device=device,
        precision=precision,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        seed=args.seed,
        log=log,
    )
    print(f"\nBenchmark finished. Results directory: {payload['output_dir']}")
    print("Files: results.json, results.csv, report.md, charts/, chart_data/")


if __name__ == "__main__":
    main()
