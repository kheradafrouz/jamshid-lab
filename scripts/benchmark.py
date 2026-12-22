"""Benchmark throughput / memory / parameters for one or all architectures.

Produces ``reports/benchmark_results.json`` and prints a Markdown table.
This is a pure model-level benchmark (no training); it uses the same
precision policy as the trainer (auto -> bf16/fp16 on CUDA).
"""

from __future__ import annotations

import argparse
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

from jamshid_lab.config.base import ModelConfig  # noqa: E402
from jamshid_lab.evaluation import throughput_benchmark  # noqa: E402
from jamshid_lab.models import (  # noqa: E402
    count_trainable_parameters,
    create_model,
    get_architecture_info,
    parameter_breakdown,
)
from jamshid_lab.utils import (  # noqa: E402
    get_logger,
    human_bytes,
    make_autocast_context,
    resolve_device,
    resolve_precision,
    write_json_atomic,
)

LAB_ROOT = Path(__file__).resolve().parent.parent


def load_arch_config(key: str) -> ModelConfig:
    path = LAB_ROOT / "configs" / "architectures" / f"{key}.toml"
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return ModelConfig.from_dict({**data.get("model", {}),
                                  "architecture": data.get("architecture", key)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="all",
                        help="Architecture key or 'all'")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    from jamshid_lab.models import available_architectures

    keys = (
        available_architectures()
        if args.arch == "all"
        else [args.arch]
    )
    device = resolve_device(args.device)
    log = get_logger("jamshid_lab.scripts.benchmark")

    results = []
    for key in keys:
        config = load_arch_config(key)
        info = get_architecture_info(key)
        model = create_model(config)
        params = count_trainable_parameters(model)
        precision = resolve_precision("auto", device)
        autocast = make_autocast_context(precision, device)
        model.to(device)

        log.info("Benchmarking %s (%s) ...", key, info.title)
        benchmark = throughput_benchmark(
            model, device, config.vocab_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            precision_context=autocast,
        )
        results.append({
            "architecture": key,
            "letter": info.letter,
            "title": info.title,
            "composition": info.composition,
            "trainable_parameters": params,
            "parameter_breakdown": parameter_breakdown(model),
            "precision": precision,
            **benchmark,
        })
        log.info(
            "%s | params %s | train tok/s %.0f | fwd tok/s %.0f | peak %s",
            key, f"{params:,}",
            benchmark["training_tokens_per_second"],
            benchmark["forward_tokens_per_second"],
            human_bytes(benchmark["peak_memory_bytes"]),
        )
        del model
        if device.type == "cuda":
            import torch

            torch.cuda.empty_cache()

    output_path = Path(args.output) if args.output else (
        LAB_ROOT / "reports" / "benchmark_results.json"
    )
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "results": results,
    }
    write_json_atomic(payload, output_path)
    log.info("Benchmark results written to %s", output_path)

    print("\n| Architecture | Params | Train tok/s | Fwd tok/s | Peak mem |")
    print("|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['letter']} ({r['architecture']}) "
            f"| {r['trainable_parameters']:,} "
            f"| {r['training_tokens_per_second']:.0f} "
            f"| {r['forward_tokens_per_second']:.0f} "
            f"| {human_bytes(r['peak_memory_bytes'])} |"
        )


if __name__ == "__main__":
    main()
