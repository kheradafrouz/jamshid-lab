"""Multi-model benchmark suite: selection, aggregation, JSON/CSV/Markdown."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from core.config import available_model_ids, load_model_config_by_id
from core.experiment import environment_info, utc_stamp
from core.registry import resolve_architecture_name
from utilities import write_json_atomic

from .charts import bar_chart, line_chart
from .performance import benchmark_model


def resolve_model_selection(selection: str | Iterable[str] | None) -> list[str]:
    """Accept 'all', comma-separated ids, architecture keys or legacy letters."""
    known = available_model_ids()
    if selection is None or selection == "" or selection == "all":
        return known
    if isinstance(selection, str):
        tokens = [t.strip() for t in selection.split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in selection if str(t).strip()]
    resolved: list[str] = []
    for token in tokens:
        if token.lower() in ("all", "*"):
            return known
        candidate = token
        try:
            canonical = resolve_architecture_name(token)
        except Exception:
            canonical = None
        match = None
        if candidate in known:
            match = candidate
        elif canonical:
            for model_id in known:
                if load_model_config_by_id(model_id).architecture == canonical:
                    match = model_id
                    break
        if match is None:
            raise ValueError(
                f"Unknown model {token!r}. Available: {', '.join(known)} (or 'all')"
            )
        if match not in resolved:
            resolved.append(match)
    return resolved


def run_benchmark_suite(
    models: str | Iterable[str] | None,
    *,
    batch_sizes: Iterable[int] = (4,),
    sequence_lengths: Iterable[int] = (128,),
    warmup_iterations: int = 2,
    measurement_iterations: int = 5,
    repetitions: int = 1,
    device: str = "auto",
    precision: str = "auto",
    output_dir: str | Path | None = None,
    seed: int = 1234,
    log=None,
) -> dict[str, Any]:
    model_ids = resolve_model_selection(models)
    stamp = utc_stamp()
    root = Path(output_dir) if output_dir else Path("results/benchmarks")
    run_dir = root / f"bench_{stamp}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = root / f"bench_{stamp}_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for model_id in model_ids:
        config = load_model_config_by_id(model_id)
        if log:
            log.info("Benchmarking %s (%s) ...", model_id, config.architecture)
        result = benchmark_model(
            config,
            model_id=model_id,
            device=device,
            precision=precision,
            batch_sizes=tuple(int(b) for b in batch_sizes),
            sequence_lengths=tuple(int(s) for s in sequence_lengths),
            warmup_iterations=int(warmup_iterations),
            measurement_iterations=int(measurement_iterations),
            repetitions=int(repetitions),
            seed=seed,
        )
        results.append(result)
        if log:
            for row in result["measurements"]:
                if row.get("skipped"):
                    continue
                log.info(
                    "%s | b=%d t=%d | infer %.0f tok/s | fwd+bwd %.0f tok/s | opt %.0f tok/s",
                    model_id, row["batch_size"], row["sequence_length"],
                    row["inference"]["tokens_per_second_median"],
                    row["forward_backward"]["tokens_per_second_median"],
                    row["optimizer_step"]["tokens_per_second_median"],
                )
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "run_id": run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment_info(),
        "settings": {
            "models": model_ids,
            "batch_sizes": list(batch_sizes),
            "sequence_lengths": list(sequence_lengths),
            "warmup_iterations": int(warmup_iterations),
            "measurement_iterations": int(measurement_iterations),
            "repetitions": int(repetitions),
            "device": device,
            "precision": precision,
            "seed": seed,
        },
        "results": results,
    }
    write_json_atomic(payload, run_dir / "results.json")
    write_benchmark_csv(results, run_dir / "results.csv")
    write_benchmark_markdown(payload, run_dir / "report.md")
    _write_charts(results, run_dir)
    payload["output_dir"] = str(run_dir)
    return payload


def _flatten_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        for row in result["measurements"]:
            if row.get("skipped"):
                continue
            rows.append({
                "model_id": row["model_id"],
                "architecture": row["architecture"],
                "total_parameters": result["model"]["total_parameters"],
                "trainable_parameters": result["model"]["trainable_parameters"],
                "device": row["device"],
                "precision": row["precision"],
                "batch_size": row["batch_size"],
                "sequence_length": row["sequence_length"],
                "initialization_seconds": row["initialization_seconds"],
                "inference_tokens_per_second": row["inference"]["tokens_per_second_median"],
                "inference_latency_ms": row["inference"]["latency_ms_per_iteration_median"],
                "forward_backward_tokens_per_second": row["forward_backward"]["tokens_per_second_median"],
                "forward_backward_latency_ms": row["forward_backward"]["latency_ms_per_iteration_median"],
                "optimizer_step_tokens_per_second": row["optimizer_step"]["tokens_per_second_median"],
                "optimizer_step_latency_ms": row["optimizer_step"]["latency_ms_per_iteration_median"],
                "peak_cuda_allocated_bytes": row["memory"]["peak_cuda_allocated_bytes"],
                "peak_cuda_reserved_bytes": row["memory"]["peak_cuda_reserved_bytes"],
                "cpu_process_max_rss_bytes": row["memory"]["cpu_process_max_rss_bytes"],
            })
    return rows


def write_benchmark_csv(results: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    rows = _flatten_rows(results)
    columns = [
        "model_id", "architecture", "total_parameters", "trainable_parameters",
        "device", "precision", "batch_size", "sequence_length",
        "initialization_seconds", "inference_tokens_per_second",
        "inference_latency_ms", "forward_backward_tokens_per_second",
        "forward_backward_latency_ms", "optimizer_step_tokens_per_second",
        "optimizer_step_latency_ms", "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes", "cpu_process_max_rss_bytes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_benchmark_markdown(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    env = payload["environment"]["hardware"]
    lines = [
        f"# Benchmark report — {payload['run_id']}",
        "",
        f"Created: {payload['created_at_utc']}",
        f"Git commit: `{payload['environment'].get('git_commit')}`",
        f"PyTorch: {payload['environment'].get('pytorch')} | Python: {payload['environment'].get('python')}",
        f"Hardware: {env.get('platform')} | CPU count: {env.get('cpu_count')} | CUDA: {env.get('cuda_available')}"
        + (f" | GPU: {env.get('gpu')}" if env.get("gpu") else ""),
        "",
        "All numbers are measured on real constructed models with synthetic random tokens. "
        "They measure speed/memory only, not language quality. GPU memory fields are `n/a` on CPU.",
        "",
        "| Model | Arch | Params | Device / precision | Batch | Seq | Init (s) | Infer tok/s | Fwd+Bwd tok/s | Opt-step tok/s | Peak GPU alloc | CPU max RSS |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["results"]:
        for row in result["measurements"]:
            if row.get("skipped"):
                lines.append(
                    f"| {row['model_id']} | {row['architecture']} | {result['model']['total_parameters']:,} "
                    f"| - | {row['batch_size']} | {row['sequence_length']} | skipped: {row['skip_reason']} "
                    "| - | - | - | - | - |"
                )
                continue
            mem = row["memory"]
            alloc = (
                f"{mem['peak_cuda_allocated_bytes'] / (1024**2):.1f} MiB"
                if mem["peak_cuda_allocated_bytes"] is not None else "n/a (CPU)"
            )
            rss = (
                f"{mem['cpu_process_max_rss_bytes'] / (1024**2):.1f} MiB"
                if mem["cpu_process_max_rss_bytes"] is not None else "n/a"
            )
            lines.append(
                f"| {row['model_id']} | {row['architecture']} | {result['model']['total_parameters']:,} "
                f"| {row['device']} / {row['precision']} | {row['batch_size']} | {row['sequence_length']} "
                f"| {row['initialization_seconds']:.3f} "
                f"| {row['inference']['tokens_per_second_median']:.0f} "
                f"| {row['forward_backward']['tokens_per_second_median']:.0f} "
                f"| {row['optimizer_step']['tokens_per_second_median']:.0f} "
                f"| {alloc} | {rss} |"
            )
    lines.extend([
        "",
        "## Measurement modes",
        "",
        "- **Inference**: eval mode, `torch.inference_mode`, forward only.",
        "- **Forward+Bwd**: `model(x)` + shifted cross-entropy + backward, no optimizer update.",
        "- **Optimizer step**: zero_grad + forward + loss + backward + AdamW(lr=1e-4) step.",
        "- CUDA timings are synchronized before and after the timed region; warmup iterations run before timing.",
        "",
        "Charts and their exact data are in `charts/` and `chart_data/`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_charts(results: list[dict[str, Any]], run_dir: Path) -> None:
    charts_dir = run_dir / "charts"
    data_dir = run_dir / "chart_data"
    first_rows = []
    for result in results:
        for row in result["measurements"]:
            if not row.get("skipped"):
                first_rows.append((result, row))
    if not first_rows:
        return
    batch_size = first_rows[0][1]["batch_size"]
    seq_len = first_rows[0][1]["sequence_length"]
    selected = [(r, row) for r, row in first_rows
                if row["batch_size"] == batch_size and row["sequence_length"] == seq_len]
    labels = [row["model_id"] for _, row in selected]
    params = [r["model"]["total_parameters"] for r, _ in selected]
    bar_chart(
        labels, params, title="Total parameter count by model",
        y_label="parameters", svg_path=charts_dir / "parameter_count.svg",
        csv_path=data_dir / "parameter_count.csv", value_format="{:,.0f}",
    )
    bar_chart(
        labels,
        [row["inference"]["tokens_per_second_median"] for _, row in selected],
        title=f"Inference throughput (batch={batch_size}, seq={seq_len})",
        y_label="tokens / second", svg_path=charts_dir / "inference_tokens_per_second.svg",
        csv_path=data_dir / "inference_tokens_per_second.csv",
    )
    bar_chart(
        labels,
        [row["forward_backward"]["tokens_per_second_median"] for _, row in selected],
        title=f"Forward+backward throughput (batch={batch_size}, seq={seq_len})",
        y_label="tokens / second", svg_path=charts_dir / "train_tokens_per_second.svg",
        csv_path=data_dir / "train_tokens_per_second.csv",
    )
    bar_chart(
        labels,
        [row["optimizer_step"]["tokens_per_second_median"] for _, row in selected],
        title=f"Optimizer-step throughput (batch={batch_size}, seq={seq_len})",
        y_label="tokens / second", svg_path=charts_dir / "optimizer_step_tokens_per_second.svg",
        csv_path=data_dir / "optimizer_step_tokens_per_second.csv",
    )
    if any(row["memory"]["peak_cuda_allocated_bytes"] is not None for _, row in selected):
        gpu_rows = [(r, row) for r, row in selected
                    if row["memory"]["peak_cuda_allocated_bytes"] is not None]
        bar_chart(
            [row["model_id"] for _, row in gpu_rows],
            [row["memory"]["peak_cuda_allocated_bytes"] / (1024**2) for _, row in gpu_rows],
            title="Peak GPU memory allocated (optimizer step)",
            y_label="MiB", svg_path=charts_dir / "peak_gpu_memory.svg",
            csv_path=data_dir / "peak_gpu_memory.csv",
        )


def write_training_charts(run_dir: str | Path, experiment_dirs: dict[str, Path] | None = None) -> list[Path]:
    """Generate loss/ppl/perplexity charts from real experiment metrics.jsonl."""
    run_dir = Path(run_dir)
    charts_dir = run_dir / "charts"
    data_dir = run_dir / "chart_data"
    train_loss: dict[str, list[tuple[float, float]]] = {}
    val_loss: dict[str, list[tuple[float, float]]] = {}
    val_ppl: dict[str, list[tuple[float, float]]] = {}
    sources = experiment_dirs or {}
    for model_id, exp_dir in sources.items():
        metrics_path = Path(exp_dir) / "metrics.jsonl"
        if not metrics_path.is_file():
            continue
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("kind") in ("initial", "validation") and "loss" in record:
                val_loss.setdefault(model_id, []).append((record["step"], record["loss"]))
                if "perplexity" in record:
                    val_ppl.setdefault(model_id, []).append((record["step"], record["perplexity"]))
            elif "loss" in record:
                train_loss.setdefault(model_id, []).append((record["step"], record["loss"]))
    written: list[Path] = []
    if train_loss:
        written.append(line_chart(
            train_loss, title="Training loss vs step", x_label="step", y_label="loss",
            svg_path=charts_dir / "training_loss.svg", csv_path=data_dir / "training_loss.csv",
        ))
    if val_loss:
        written.append(line_chart(
            val_loss, title="Validation loss vs step", x_label="step", y_label="validation loss",
            svg_path=charts_dir / "validation_loss.svg", csv_path=data_dir / "validation_loss.csv",
        ))
    if val_ppl:
        written.append(line_chart(
            val_ppl, title="Validation perplexity vs step", x_label="step", y_label="perplexity",
            svg_path=charts_dir / "validation_perplexity.svg",
            csv_path=data_dir / "validation_perplexity.csv",
        ))
    return written


__all__ = [
    "resolve_model_selection",
    "run_benchmark_suite",
    "write_benchmark_csv",
    "write_benchmark_markdown",
    "write_training_charts",
]
