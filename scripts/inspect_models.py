"""Inspect architectures: composition, exact parameter counts, breakdown.

Examples::

    python scripts/inspect.py --arch all
    python scripts/inspect.py --arch mamba_gqa --json reports/params_mamba_gqa.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from jamshid_lab.config.base import ModelConfig  # noqa: E402
from jamshid_lab.models import (  # noqa: E402
    count_trainable_parameters,
    create_model,
    get_architecture_info,
    parameter_breakdown,
)
from jamshid_lab.utils import write_json_atomic  # noqa: E402

LAB_ROOT = Path(__file__).resolve().parent.parent


def load_arch_config(key: str) -> ModelConfig:
    path = LAB_ROOT / "configs" / "architectures" / f"{key}.toml"
    with path.open("rb") as handle:
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            import tomli as tomllib

        data = tomllib.load(handle)
    return ModelConfig.from_dict({**data.get("model", {}),
                                  "architecture": data.get("architecture", key)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="all")
    parser.add_argument("--json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    from jamshid_lab.models import available_architectures

    keys = available_architectures() if args.arch == "all" else [args.arch]

    payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "architectures": []}
    baseline_params = None

    print(f"{'arch':<22}{'params':>14}  {'vs baseline':>12}  composition")
    print("-" * 88)
    for key in keys:
        config = load_arch_config(key)
        model = create_model(config)
        info = get_architecture_info(key)
        params = count_trainable_parameters(model)
        if key == "baseline":
            baseline_params = params
        delta = (
            "" if baseline_params is None
            else f"{(params - baseline_params) / baseline_params * 100:+.2f}%"
        )
        print(f"{key:<22}{params:>14,}  {delta:>12}  {info.composition}")
        payload["architectures"].append({
            "key": key,
            "letter": info.letter,
            "title": info.title,
            "trainable_parameters": params,
            "vs_baseline": delta or "reference",
            "parameter_breakdown": parameter_breakdown(model),
            "layer_composition": model.layer_composition(),
            "config": config.to_dict(),
        })
        del model

    if args.json:
        write_json_atomic(payload, args.json)
        print(f"\nJSON written to {args.json}")


if __name__ == "__main__":
    main()
