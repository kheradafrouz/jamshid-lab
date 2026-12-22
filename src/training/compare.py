"""Multi-model training comparison runner shared by experiment CLIs."""

from __future__ import annotations

import csv
import gc
import math
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from benchmarking.suite import resolve_model_selection, write_training_charts
from core.experiment import environment_info, utc_stamp
from utilities import write_json_atomic

from .runner import DEFAULT_EXPERIMENTS_ROOT, build_experiment_config, run_training_experiment


def _summary_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    training = summary.get("training", {})
    best_loss = training.get("best_validation_loss")
    last_loss = training.get("last_validation_loss")
    elapsed = training.get("elapsed_seconds")
    tokens = training.get("tokens_seen")
    metrics = {
        "optimizer_steps": training.get("optimizer_steps"),
        "global_step": training.get("global_steps"),
        "tokens_seen": tokens,
        "best_validation_loss": best_loss,
        "final_validation_loss": last_loss,
        "elapsed_seconds": elapsed,
        "tokens_per_second": (float(tokens) / float(elapsed)) if tokens and elapsed else None,
        "trainable_parameters": summary.get("model", {}).get("trainable_parameters"),
        "total_parameters": summary.get("model", {}).get("total_parameters"),
    }
    if best_loss is not None:
        metrics["best_validation_perplexity"] = math.exp(min(float(best_loss), 20.0))
    if last_loss is not None:
        metrics["final_validation_perplexity"] = math.exp(min(float(last_loss), 20.0))
    return metrics


def run_training_comparison(
    model_selection: str | Iterable[str] | None = "all",
    *,
    preset: str = "smoke",
    max_steps: int = 20,
    eval_every: int = 10,
    eval_batches: int = 4,
    ckpt_interval: int = 10,
    overrides: Iterable[str] = (),
    output_root: str | Path | None = None,
    run_tag: str | None = None,
    seed: int = 42,
    device: str = "auto",
    precision: str = "auto",
    trusted_checkpoints: bool = False,
    log=None,
) -> dict[str, Any]:
    """Run the same training configuration for selected models sequentially."""
    model_ids = resolve_model_selection(model_selection)
    root = Path(output_root) if output_root else DEFAULT_EXPERIMENTS_ROOT
    run_tag = run_tag or f"training_compare_{utc_stamp()}"
    run_dir = root / run_tag
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = root / f"{run_tag}_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Config equality: all comparable runs share these overrides.
    common = [
        f"training.max_steps={int(max_steps)}",
        f"training.val_interval={int(eval_every)}",
        f"training.val_batches={int(eval_batches)}",
        f"training.ckpt_interval={int(ckpt_interval)}",
        f"training.seed={int(seed)}",
        f"training.device={device}",
        f"training.precision={precision}",
        *list(overrides),
    ]
    results: list[dict[str, Any]] = []
    experiment_dirs: dict[str, Path] = {}
    for model_id in model_ids:
        exp_name = f"{run_tag.rsplit('_', 1)[0]}_{model_id}" if run_tag else f"compare_{model_id}"
        exp_dir = run_dir / model_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        experiment_dirs[model_id] = exp_dir
        record: dict[str, Any] = {
            "model_id": model_id,
            "experiment_name": exp_name,
            "run_dir": str(exp_dir),
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            config, source = build_experiment_config(
                model_id, preset=preset, overrides=common, experiment_name=exp_name,
            )
            record["architecture"] = config.architecture
            if log:
                log.info("[%s] starting: steps=%s eval_every=%s", model_id, max_steps, eval_every)
            summary, metadata = run_training_experiment(
                config, exp_dir, source_toml=source,
                trusted_checkpoints=trusted_checkpoints,
                logger_name=f"lab.compare.{exp_name}",
            )
            record["status"] = "completed"
            record["metrics"] = _summary_metrics(summary)
            record["layer_composition"] = metadata.get("layer_composition")
            if log:
                log.info("[%s] completed: best_val_loss=%s",
                         model_id, record["metrics"].get("best_validation_loss"))
        except Exception as exc:  # keep sequential runs independent
            record["status"] = "failed"
            record["error_type"] = type(exc).__name__
            record["error"] = str(exc)
            record["traceback"] = traceback.format_exc()
            if log:
                log.exception("[%s] failed", model_id)
            (exp_dir / "error.txt").write_text(record["traceback"], encoding="utf-8")
        finally:
            record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json_atomic(record, exp_dir / "run_result.json")
            results.append(record)
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    payload = {
        "run_id": run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment_info(),
        "settings": {
            "models": model_ids,
            "preset": preset,
            "max_steps": int(max_steps),
            "eval_every": int(eval_every),
            "eval_batches": int(eval_batches),
            "seed": int(seed),
            "device": device,
            "precision": precision,
            "overrides": common,
            "comparability_note": (
                "All models share the same overrides. Model TOMLs differ in "
                "parameter budget/composition by design; differences are "
                "recorded per model in each run's resolved_config.json."
            ),
        },
        "completed": sum(r["status"] == "completed" for r in results),
        "failed": sum(r["status"] == "failed" for r in results),
        "results": results,
    }
    write_json_atomic(payload, run_dir / "comparison_results.json")
    _write_csv(results, run_dir / "comparison_results.csv")
    _write_markdown(payload, run_dir / "comparison_report.md")
    try:
        write_training_charts(run_dir, experiment_dirs)
    except Exception:
        if log:
            log.exception("Chart generation failed")
    payload["output_dir"] = str(run_dir)
    return payload


def _write_csv(results: list[dict[str, Any]], path: Path) -> None:
    columns = [
        "model_id", "architecture", "status", "trainable_parameters", "total_parameters",
        "global_step", "optimizer_steps", "tokens_seen", "best_validation_loss",
        "best_validation_perplexity", "final_validation_loss",
        "final_validation_perplexity", "tokens_per_second", "elapsed_seconds",
        "run_dir", "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in results:
            metrics = record.get("metrics", {})
            writer.writerow({
                "model_id": record.get("model_id"),
                "architecture": record.get("architecture"),
                "status": record.get("status"),
                "trainable_parameters": metrics.get("trainable_parameters"),
                "total_parameters": metrics.get("total_parameters"),
                "global_step": metrics.get("global_step"),
                "optimizer_steps": metrics.get("optimizer_steps"),
                "tokens_seen": metrics.get("tokens_seen"),
                "best_validation_loss": metrics.get("best_validation_loss"),
                "best_validation_perplexity": metrics.get("best_validation_perplexity"),
                "final_validation_loss": metrics.get("final_validation_loss"),
                "final_validation_perplexity": metrics.get("final_validation_perplexity"),
                "tokens_per_second": metrics.get("tokens_per_second"),
                "elapsed_seconds": metrics.get("elapsed_seconds"),
                "run_dir": record.get("run_dir"),
                "error": record.get("error"),
            })


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    env = payload["environment"]["hardware"]
    lines = [
        f"# Training comparison report — {payload['run_id']}",
        "",
        f"Created: {payload['created_at_utc']}",
        f"Git commit: `{payload['environment'].get('git_commit')}` | "
        f"PyTorch {payload['environment'].get('pytorch')} | "
        f"Python {payload['environment'].get('python')}",
        f"Hardware: {env.get('platform')} | CPU count: {env.get('cpu_count')} | "
        f"CUDA: {env.get('cuda_available')}",
        f"Preset: `{payload['settings']['preset']}` | max_steps: {payload['settings']['max_steps']} | "
        f"eval_every: {payload['settings']['eval_every']} | seed: {payload['settings']['seed']} | "
        f"device: {payload['settings']['device']} | precision: {payload['settings']['precision']}",
        "",
        "All completed runs use the same data, tokenizer, context, batch size, "
        "optimizer settings and evaluation procedure through the shared overrides. "
        "Model parameter counts differ by design and are reported below.",
        "",
        "| Model | Arch | Status | Params | Optimizer steps | Tokens | Best val loss | Best ppl | Final val loss | Tokens/s | Elapsed (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in payload["results"]:
        m = record.get("metrics", {})
        lines.append(
            f"| {record.get('model_id')} | {record.get('architecture')} "
            f"| {record.get('status')} "
            f"| {m.get('trainable_parameters', 0) or 0:,} "
            f"| {m.get('optimizer_steps', '-')} | {m.get('tokens_seen', '-')} "
            f"| {m.get('best_validation_loss', '-')} | {m.get('best_validation_perplexity', '-')} "
            f"| {m.get('final_validation_loss', '-')} | {m.get('tokens_per_second', '-')} "
            f"| {m.get('elapsed_seconds', '-')} |"
        )
        if record.get("status") == "failed":
            lines.append(f"| ↳ error | {record.get('error_type')} | {record.get('error')} | | | | | | | | |")
    lines.extend([
        "",
        "Training loss, validation loss and perplexity curves are in `charts/` with "
        "their exact plotted values in `chart_data/`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


__all__ = ["run_training_comparison"]
