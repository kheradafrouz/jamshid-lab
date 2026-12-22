"""Generate SVG charts from real experiment metric files.

Examples::

    python scripts/generate_charts.py --results-dir results/experiments/<run>
    python scripts/generate_charts.py --metrics results/experiments/<run>/<model>/metrics.jsonl --label model_a
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from benchmarking.suite import write_training_charts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=None,
                        help="Directory with model subdirectories containing metrics.jsonl")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help="One or more metrics.jsonl files (paired with --labels)")
    parser.add_argument("--labels", nargs="+", default=None)
    args = parser.parse_args()

    if args.results_dir:
        root = Path(args.results_dir)
        experiments = {}
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "metrics.jsonl").is_file():
                experiments[child.name] = child
        if not experiments:
            raise SystemExit(f"No metrics.jsonl found below {root}")
        charts = write_training_charts(root, experiments)
    else:
        if not args.metrics:
            raise SystemExit("Provide --results-dir or --metrics")
        labels = args.labels or [Path(p).parent.name for p in args.metrics]
        root = Path(args.metrics[0]).parent
        charts = write_training_charts(
            root, {label: Path(path).parent for label, path in zip(labels, args.metrics)}
        )
    for chart in charts:
        print(chart)
    if not charts:
        print("No chart data found.")


if __name__ == "__main__":
    main()
