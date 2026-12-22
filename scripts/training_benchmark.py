"""Run the same 1,000-step real-corpus training experiment for all architectures.

This script deliberately reuses the project's canonical train.py configuration
builder, DataLoader pipeline, model factory, and Trainer. It does not read
Parquet files, invoke the tokenizer, or create/rebuild any dataset cache.

Run from the laboratory root:
    python scripts/training_benchmark.py

Optional:
    python scripts/training_benchmark.py --arch baseline pure_mamba
    python scripts/training_benchmark.py --output-root experiments/my_comparison
    python scripts/training_benchmark.py --preset pilot --max-steps 1000
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from _bootstrap import bootstrap

bootstrap()  # Set import path before importing project modules.

from jamshid_lab.config import ConfigError
from jamshid_lab.data import build_dataloaders
from jamshid_lab.models import (
    available_architectures,
    count_trainable_parameters,
    create_model,
    get_architecture_info,
)
from jamshid_lab.training import Trainer
from jamshid_lab.utils import get_logger, set_seed

# Reuse the exact architecture/preset merge logic used by scripts/train.py.
# Since this file is in the same scripts directory, that module is importable.
from train import build_config


LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = LAB_ROOT / "experiments" / "full_7_models"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def json_default(value: Any) -> str:
    """Keep result writing robust if a component returns a non-JSON value."""
    return str(value)


def write_json_atomic(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )
    temp_path.replace(path)


def extract_training_metrics(summary: Any) -> dict[str, Any]:
    if not isinstance(summary, dict):
        return {}
    training = summary.get("training", {})
    if not isinstance(training, dict):
        return {}
    keys = (
        "optimizer_steps",
        "best_validation_loss",
        "best_validation_perplexity",
        "final_validation_loss",
        "final_validation_perplexity",
        "elapsed_seconds",
    )
    metrics = {key: training[key] for key in keys if key in training}
    if "global_steps" in training:
        metrics["global_step"] = training["global_steps"]
    best_loss = training.get("best_validation_loss")
    if best_loss is not None:
        metrics["best_validation_perplexity"] = math.exp(min(float(best_loss), 20.0))
    last_loss = training.get("last_validation_loss")
    if last_loss is not None:
        metrics["final_validation_loss"] = last_loss
        metrics["final_validation_perplexity"] = math.exp(min(float(last_loss), 20.0))
    return metrics


def run_one_architecture(
    arch: str,
    *,
    preset: str,
    max_steps: int,
    validation_interval: int,
    validation_batches: int,
    checkpoint_interval: int,
    output_root: Path,
    run_tag: str,
    logger,
) -> dict[str, Any]:
    """Build and train one architecture; return a machine-readable result."""
    experiment_name = f"{run_tag}_{arch}"
    run_dir = output_root / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "architecture": arch,
        "experiment_name": experiment_name,
        "run_dir": str(run_dir),
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    model = None
    loaders = None
    trainer = None

    try:
        # Match scripts/train.py: architecture TOML + preset TOML, then
        # apply only experiment-wide overrides for a fair comparison.
        args = SimpleNamespace(
            config=None,
            arch=arch,
            preset=preset,
            name=experiment_name,
            set=[
                f"training.max_steps={max_steps}",
                f"training.val_interval={validation_interval}",
                f"training.val_batches={validation_batches}",
                f"training.ckpt_interval={checkpoint_interval}",
            ],
        )
        config = build_config(args)

        info = get_architecture_info(config.architecture)
        logger.info(
            "[%s] Architecture: %s | composition: %s",
            arch,
            info.title,
            info.composition,
        )

        # Keep a complete snapshot of the effective config for reproducibility.
        from jamshid_lab.config import write_config_snapshot

        write_config_snapshot(config, run_dir / "config_snapshot.json")

        set_seed(config.training.seed)
        model = create_model(config.model)
        parameter_count = count_trainable_parameters(model)
        result["trainable_parameters"] = parameter_count
        result["composition"] = info.composition
        result["references"] = info.references

        write_json_atomic(
            {
                "architecture": config.architecture,
                "title": info.title,
                "composition": info.composition,
                "references": info.references,
                "trainable_parameters": parameter_count,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
            run_dir / "model_metadata.json",
        )

        # Canonical data path: use the already-prepared U13 tokenized dataset.
        # No Parquet loading, tokenization, packing, or cache creation here.
        loaders = build_dataloaders(
            config.data,
            context_length=config.model.context_length,
        )
        logger.info(
            "[%s] Data ready: %s",
            arch,
            ", ".join(
                f"{split}={len(loader)} batches"
                for split, loader in loaders.items()
            ),
        )

        # Each architecture gets a fresh run directory, so maybe_resume()
        # cannot accidentally pick up a checkpoint from another architecture
        # or an earlier comparison run.
        trainer = Trainer(config, model, loaders, run_dir)
        trainer.maybe_resume()
        summary = trainer.train()

        result["status"] = "completed"
        result["training_metrics"] = extract_training_metrics(summary)
        result["training_summary"] = summary
        logger.info(
            "[%s] Completed | best_validation_loss=%s",
            arch,
            result["training_metrics"].get("best_validation_loss"),
        )

    except Exception as exc:
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        logger.exception("[%s] Training failed; continuing to next architecture.", arch)

    finally:
        result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json_atomic(result, run_dir / "run_result.json")

        # Release references and CUDA allocations before the next model.
        del trainer, loaders, model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            logger.exception("[%s] CUDA cleanup raised an exception.", arch)

    return result


def write_comparison_files(results: list[dict[str, Any]], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_count": len(results),
            "completed": sum(r.get("status") == "completed" for r in results),
            "failed": sum(r.get("status") == "failed" for r in results),
            "results": results,
        },
        output_root / "comparison_results.json",
    )

    columns = [
        "architecture",
        "status",
        "trainable_parameters",
        "global_step",
        "best_validation_loss",
        "best_validation_perplexity",
        "elapsed_seconds",
        "run_dir",
        "error",
    ]
    with (output_root / "comparison_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            metrics = result.get("training_metrics", {})
            writer.writerow(
                {
                    "architecture": result.get("architecture"),
                    "status": result.get("status"),
                    "trainable_parameters": result.get("trainable_parameters"),
                    "global_step": metrics.get("global_step")
                    or metrics.get("optimizer_steps"),
                    "best_validation_loss": metrics.get("best_validation_loss"),
                    "best_validation_perplexity": metrics.get(
                        "best_validation_perplexity"
                    ),
                    "elapsed_seconds": metrics.get("elapsed_seconds"),
                    "run_dir": result.get("run_dir"),
                    "error": result.get("error"),
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arch",
        nargs="+",
        default=None,
        help="Optional subset of architecture keys. Default: every registered architecture.",
    )
    parser.add_argument("--preset", default="pilot")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--val-interval", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=24)
    parser.add_argument("--ckpt-interval", type=int, default=200)
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Parent directory for this comparison run.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Name prefix. Defaults to full7_<UTC timestamp>.",
    )
    args = parser.parse_args()

    if args.max_steps <= 0:
        parser.error("--max-steps must be positive.")
    if args.val_interval <= 0 or args.ckpt_interval <= 0:
        parser.error("--val-interval and --ckpt-interval must be positive.")
    if args.val_batches <= 0:
        parser.error("--val-batches must be positive.")

    registered = list(available_architectures())
    architectures = args.arch or registered
    unknown = [name for name in architectures if name not in registered]
    if unknown:
        parser.error(
            f"Unknown architecture(s): {', '.join(unknown)}. "
            f"Available: {', '.join(registered)}"
        )

    output_root = Path(args.output_root).resolve()
    run_tag = args.run_tag or f"full7_{utc_stamp()}"
    comparison_dir = output_root / run_tag
    comparison_dir.mkdir(parents=True, exist_ok=False)

    logger = get_logger(
        f"jamshid_lab.scripts.run_full_7_models.{run_tag}",
        comparison_dir / "comparison.log",
    )

    logger.info("Starting architecture comparison: %s", ", ".join(architectures))
    logger.info(
        "Preset=%s | max_steps=%d | val_interval=%d | val_batches=%d | ckpt_interval=%d",
        args.preset,
        args.max_steps,
        args.val_interval,
        args.val_batches,
        args.ckpt_interval,
    )
    logger.info("Comparison output: %s", comparison_dir)

    results: list[dict[str, Any]] = []
    for index, arch in enumerate(architectures, start=1):
        logger.info(
            "========== [%d/%d] %s ==========",
            index,
            len(architectures),
            arch,
        )
        result = run_one_architecture(
            arch,
            preset=args.preset,
            max_steps=args.max_steps,
            validation_interval=args.val_interval,
            validation_batches=args.val_batches,
            checkpoint_interval=args.ckpt_interval,
            output_root=comparison_dir,
            run_tag=run_tag,
            logger=logger,
        )
        results.append(result)
        write_comparison_files(results, comparison_dir)

    completed = sum(r["status"] == "completed" for r in results)
    failed = len(results) - completed
    logger.info(
        "Comparison finished: %d completed, %d failed. Results: %s",
        completed,
        failed,
        comparison_dir,
    )
    print(f"\nComparison finished: {completed} completed, {failed} failed.")
    print(f"Results directory: {comparison_dir}")
    print(f"JSON: {comparison_dir / 'comparison_results.json'}")
    print(f"CSV:  {comparison_dir / 'comparison_results.csv'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
