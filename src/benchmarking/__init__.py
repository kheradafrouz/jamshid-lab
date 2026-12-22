"""Benchmarking package: performance, training comparison and charts."""

from .charts import bar_chart, line_chart
from .performance import benchmark_model
from .suite import (
    resolve_model_selection,
    run_benchmark_suite,
    write_benchmark_csv,
    write_benchmark_markdown,
    write_training_charts,
)

__all__ = [
    "bar_chart",
    "benchmark_model",
    "line_chart",
    "resolve_model_selection",
    "run_benchmark_suite",
    "write_benchmark_csv",
    "write_benchmark_markdown",
    "write_training_charts",
]
