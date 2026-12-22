"""Run a list of experiment TOML files sequentially.

Examples::

    python scripts/run_experiments.py --configs configs/experiments/pilot_model_a.toml
    python scripts/run_experiments.py --configs configs/experiments/
    python scripts/run_experiments.py --models base,model_g --preset smoke --max-steps 10
"""

from __future__ import annotations

import argparse
import traceback
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from core.experiment import environment_info, utc_stamp  # noqa: E402
from training.compare import run_training_comparison  # noqa: E402
from training.runner import (  # noqa: E402
    DEFAULT_EXPERIMENTS_ROOT,
    build_experiment_config,
    run_training_experiment,
)
from utilities import get_logger, write_json_atomic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=None,
                        help="Experiment TOML files or directories")
    parser.add_argument("--models", default=None, help="Alternatively compare model ids")
    parser.add_argument("--preset", default="smoke")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()

    log = get_logger("lab.scripts.run_experiments")
    root = Path(args.output_root) if args.output_root else DEFAULT_EXPERIMENTS_ROOT

    if args.models:
        overrides = list(args.set or [])
        if args.max_steps is not None:
            overrides.append(f"training.max_steps={args.max_steps}")
        if args.eval_every is not None:
            overrides.append(f"training.val_interval={args.eval_every}")
        if args.device:
            overrides.append(f"training.device={args.device}")
        if args.precision:
            overrides.append(f"training.precision={args.precision}")
        payload = run_training_comparison(
            args.models, preset=args.preset, max_steps=args.max_steps or 10,
            eval_every=args.eval_every or max(1, (args.max_steps or 10) // 2),
            overrides=overrides, output_root=root,
            run_tag=f"experiments_{utc_stamp()}", log=log,
        )
        print(f"Results: {payload['output_dir']}")
        return

    if not args.configs:
        raise SystemExit("Provide --configs or --models")

    files: list[Path] = []
    for item in args.configs:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(path.glob("*.toml")))
        else:
            files.append(path)
    if not files:
        raise SystemExit("No experiment TOML files found")

    run_root = root / f"experiments_{utc_stamp()}"
    run_root.mkdir(parents=True, exist_ok=True)
    overrides = list(args.set or [])
    if args.max_steps is not None:
        overrides.append(f"training.max_steps={args.max_steps}")
    if args.eval_every is not None:
        overrides.append(f"training.val_interval={args.eval_every}")
    if args.device:
        overrides.append(f"training.device={args.device}")
    if args.precision:
        overrides.append(f"training.precision={args.precision}")

    results = []
    for path in files:
        record = {"config": str(path), "status": "running"}
        try:
            config, source = build_experiment_config(experiment_config=path, overrides=overrides)
            exp_dir = run_root / (config.experiment_name or path.stem)
            log.info("Running %s -> %s", path, exp_dir)
            summary, metadata = run_training_experiment(
                config, exp_dir, source_toml=source,
                trusted_checkpoints=args.trust_checkpoint,
            )
            record.update({
                "status": "completed", "run_dir": str(exp_dir),
                "trainable_parameters": metadata.get("trainable_parameters"),
                "best_validation_loss": summary["training"].get("best_validation_loss"),
                "global_steps": summary["training"].get("global_steps"),
            })
        except Exception as exc:
            record.update({"status": "failed", "error": str(exc),
                           "traceback": traceback.format_exc()})
            log.exception("Experiment %s failed", path)
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        results.append(record)
    payload = {
        "run_id": run_root.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment_info(),
        "results": results,
    }
    write_json_atomic(payload, run_root / "experiments_summary.json")
    print(f"Results: {run_root}")


if __name__ == "__main__":
    main()
