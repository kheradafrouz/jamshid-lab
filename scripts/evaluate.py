"""Evaluate a checkpoint: validation/test loss, perplexity, throughput,
parameter count, checkpoint size and (optionally) a text-generation sample.

Works with both new v3 checkpoints (any architecture) and the legacy
version-2 GPT-2 baseline checkpoints produced by ``training_pilot.py``.

Examples::

    python scripts/evaluate.py --checkpoint training/v0.1/runs/jamshid_12m_v0_0_1/experiment_004/best.pt
    python scripts/evaluate.py --checkpoint experiments/pilot_baseline/best.pt --split test --generate
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402

import torch  # noqa: E402

from jamshid_lab.config.base import DataConfig, EvalConfig, ModelConfig  # noqa: E402
from jamshid_lab.data import build_dataloaders  # noqa: E402
from jamshid_lab.evaluation import (  # noqa: E402
    checkpoint_size_bytes,
    evaluate_loss,
    generate_text,
    throughput_benchmark,
)
from jamshid_lab.models import (  # noqa: E402
    count_trainable_parameters,
    create_model,
    get_architecture_info,
    parameter_breakdown,
)
from jamshid_lab.tokenization import load_tokenizer  # noqa: E402
from jamshid_lab.training import (  # noqa: E402
    load_checkpoint_payload,
    load_state_from_checkpoint,
)
from jamshid_lab.utils import (  # noqa: E402
    get_logger,
    make_autocast_context,
    resolve_device,
    resolve_precision,
    write_json_atomic,
)

LAB_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--eval-batches", type=int, default=0,
                        help="0 = full split")
    parser.add_argument("--generate", action="store_true",
                        help="Add a text-generation sample (requires tokenizer)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--tokenizer-dir", default=None,
                        help="Override the Hekmat tokenizer model directory")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--benchmark", action="store_true",
                        help="Also run a throughput benchmark")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dataset-dir", default=None,
                        help="Override the tokenized dataset directory")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Allow pickle loading for a checkpoint from a source you trust")
    parser.add_argument("--output", default=None, help="JSON output path")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    device = resolve_device(args.device)
    log = get_logger("jamshid_lab.scripts.evaluate")

    # --- build the model from checkpoint metadata -------------------------
    raw = load_checkpoint_payload(
        checkpoint_path, trusted=args.trust_checkpoint
    )
    version = raw.get("version")
    if version == 3:
        architecture = raw["architecture"]
        model_config = ModelConfig.from_dict(raw["model_config"])
    elif version == 2:
        architecture = "baseline"
        legacy_model = raw.get("run_config", {}).get("model", {})
        model_config = ModelConfig.from_dict({**legacy_model, "architecture": "baseline"})
    else:
        raise SystemExit(f"Unrecognized checkpoint version: {version!r}")

    info = get_architecture_info(architecture)
    model = create_model(model_config)
    metadata = load_state_from_checkpoint(
        checkpoint_path, model, strict=True, checkpoint_data=raw
    )
    model.to(device)
    model.eval()
    log.info(
        "Loaded %s checkpoint: architecture=%s step=%s",
        "legacy" if metadata["legacy"] else "v3",
        architecture, metadata["global_step"],
    )

    precision = resolve_precision("auto", device)
    autocast = make_autocast_context(precision, device)

    # --- data ---------------------------------------------------------------
    saved_data_config = raw.get("run_config", {}).get("data", {})
    if not isinstance(saved_data_config, dict):
        saved_data_config = {}
    data_config = DataConfig(**saved_data_config)
    if args.dataset_dir:
        data_config.dataset_dir = args.dataset_dir
    # Keep the saved data context intact here; build_dataloaders receives
    # the model context explicitly and adapts an automatic stride safely.
    data_config.resolve()
    loaders = build_dataloaders(data_config, context_length=model_config.context_length)
    if args.split not in loaders:
        raise SystemExit(f"Split {args.split!r} not available.")

    eval_config = EvalConfig()
    metrics = evaluate_loss(
        model, loaders[args.split], device, autocast,
        max_batches=args.eval_batches or None,
    )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_version": version,
        "legacy_checkpoint": bool(metadata["legacy"]),
        "architecture": architecture,
        "architecture_title": info.title,
        "global_step": metadata["global_step"],
        "trainable_parameters": count_trainable_parameters(model),
        "parameter_breakdown": parameter_breakdown(model),
        "checkpoint_size_bytes": checkpoint_size_bytes(checkpoint_path),
        "device": str(device),
        "precision": precision,
        "split": args.split,
        **metrics,
    }

    if args.benchmark:
        result["throughput"] = throughput_benchmark(
            model, device, model_config.vocab_size,
            seq_len=min(model_config.context_length, 512),
            batch_size=eval_config.benchmark_batch_size,
            warmup_steps=eval_config.benchmark_warmup_steps,
            measure_steps=eval_config.benchmark_steps,
            precision_context=autocast,
        )

    if args.generate:
        tokenizer = load_tokenizer(args.tokenizer_dir)
        generation = generate_text(
            model, tokenizer,
            prompt=args.prompt or eval_config.generation_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=eval_config.generation_temperature,
            top_k=eval_config.generation_top_k,
            seed=eval_config.generation_seed,
            device=device,
            context_length=model_config.context_length,
            eos_id=tokenizer.eos_id,
        )
        result["generation"] = generation

    output_path = Path(args.output) if args.output else (
        LAB_ROOT / "reports" / f"evaluate_{checkpoint_path.stem}_{args.split}.json"
    )
    write_json_atomic(result, output_path)
    log.info("Evaluation written to %s", output_path)
    log.info(
        "%s | loss %.4f | ppl %.2f | params %s",
        architecture, metrics["loss"], metrics["perplexity"],
        f"{result['trainable_parameters']:,}",
    )
    if "generation" in result:
        log.info("Generation sample: %r", result["generation"]["generated_text"][:200])


if __name__ == "__main__":
    main()
