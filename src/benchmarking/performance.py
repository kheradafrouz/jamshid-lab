"""Model performance benchmarking (no long training required).

Separates measurement modes clearly:
- ``inference``: forward pass only, eval mode, no autograd graph;
- ``forward_backward``: training forward + next-token loss + backward;
- ``optimizer_step``: the complete training step including AdamW update.
"""

from __future__ import annotations

import math
import os
import resource
import statistics
import time
from typing import Any, Callable

import torch

from architectures.common.losses import next_token_loss
from core.config.base import ModelConfig
from core.experiment import environment_info
from core.model_factory import (
    count_parameters,
    count_trainable_parameters,
    create_model,
    model_metadata,
    parameter_breakdown,
)
from utilities import (
    make_autocast_context,
    resolve_device,
    resolve_precision,
    set_seed,
)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cpu_rss_bytes() -> int | None:
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # On Linux ru_maxrss is in KiB, on macOS in bytes.
        return int(usage.ru_maxrss * (1 if os.uname().sysname == "Darwin" else 1024))
    except Exception:  # pragma: no cover
        return None


def _measure(mode: str, device: torch.device, warmup: int, iterations: int,
             tokens_per_iter: int, step_fn: Callable[[], None], autocast) -> dict[str, Any]:
    with autocast:
        for _ in range(warmup):
            step_fn()
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with autocast:
        for _ in range(iterations):
            step_fn()
    _synchronize(device)
    elapsed = time.perf_counter() - started
    peak_alloc = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    peak_reserved = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )
    total_tokens = tokens_per_iter * iterations
    return {
        "mode": mode,
        "iterations": iterations,
        "warmup_iterations": warmup,
        "total_seconds": elapsed,
        "latency_ms_per_iteration": elapsed / max(iterations, 1) * 1000.0,
        "tokens_per_second": total_tokens / max(elapsed, 1e-9),
        "peak_cuda_allocated_bytes": peak_alloc,
        "peak_cuda_reserved_bytes": peak_reserved,
    }


def benchmark_model(
    config: ModelConfig,
    *,
    model_id: str = "",
    device: str | torch.device = "auto",
    precision: str = "auto",
    batch_sizes: tuple[int, ...] | list[int] = (4,),
    sequence_lengths: tuple[int, ...] | list[int] = (128,),
    warmup_iterations: int = 2,
    measurement_iterations: int = 5,
    repetitions: int = 1,
    measure_memory: bool = True,
    seed: int = 1234,
) -> dict[str, Any]:
    """Benchmark one model configuration across batch sizes and sequence lengths."""
    if measurement_iterations <= 0 or warmup_iterations < 0 or repetitions <= 0:
        raise ValueError("iterations must be positive and warmup/repetitions valid")
    torch_device = resolve_device(str(device))
    resolved_precision = resolve_precision(precision, torch_device)
    autocast = make_autocast_context(resolved_precision, torch_device)
    set_seed(seed)

    init_started = time.perf_counter()
    model = create_model(config)
    initialization_seconds = time.perf_counter() - init_started
    model.to(torch_device)
    metadata = model_metadata(model, config)

    rows: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        for seq_len in sequence_lengths:
            if int(seq_len) > config.context_length:
                rows.append({
                    "model_id": model_id,
                    "architecture": config.architecture,
                    "batch_size": int(batch_size),
                    "sequence_length": int(seq_len),
                    "skipped": True,
                    "skip_reason": (
                        f"sequence length {seq_len} exceeds context_length "
                        f"{config.context_length}"
                    ),
                })
                continue
            set_seed(seed)
            x = torch.randint(0, config.vocab_size, (int(batch_size), int(seq_len)),
                              device=torch_device)
            y = torch.randint(0, config.vocab_size, (int(batch_size), int(seq_len)),
                              device=torch_device)
            tokens_per_iter = int(batch_size) * int(seq_len)

            def inference_step():
                with torch.inference_mode():
                    model(x)

            def forward_backward_step():
                model.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = next_token_loss(logits, y)
                loss.backward()

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)

            def optimizer_step():
                model.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = next_token_loss(logits, y)
                loss.backward()
                optimizer.step()

            per_rep: list[dict[str, Any]] = []
            was_training = model.training
            try:
                for _ in range(int(repetitions)):
                    model.eval()
                    inf = _measure("inference", torch_device, warmup_iterations,
                                   measurement_iterations, tokens_per_iter,
                                   inference_step, autocast)
                    model.train()
                    fb = _measure("forward_backward", torch_device, warmup_iterations,
                                  measurement_iterations, tokens_per_iter,
                                  forward_backward_step, autocast)
                    # Reset gradients before optimizer timing.
                    model.zero_grad(set_to_none=True)
                    opt = _measure("optimizer_step", torch_device, warmup_iterations,
                                   measurement_iterations, tokens_per_iter,
                                   optimizer_step, autocast)
                    per_rep.append({"inference": inf, "forward_backward": fb,
                                    "optimizer_step": opt})
            finally:
                model.train(was_training)

            def aggregate(mode: str) -> dict[str, Any]:
                infos = [rep[mode] for rep in per_rep]
                tps = [i["tokens_per_second"] for i in infos]
                lat = [i["latency_ms_per_iteration"] for i in infos]
                peak_alloc = [i["peak_cuda_allocated_bytes"] for i in infos
                              if i["peak_cuda_allocated_bytes"] is not None]
                peak_res = [i["peak_cuda_reserved_bytes"] for i in infos
                            if i["peak_cuda_reserved_bytes"] is not None]
                return {
                    "mode": mode,
                    "tokens_per_second_median": statistics.median(tps),
                    "tokens_per_second_mean": statistics.fmean(tps),
                    "latency_ms_per_iteration_median": statistics.median(lat),
                    "iterations": int(measurement_iterations),
                    "warmup_iterations": int(warmup_iterations),
                    "repetitions": int(repetitions),
                    "tokens_per_second_runs": tps,
                    "latency_ms_runs": lat,
                    "peak_cuda_allocated_bytes": max(peak_alloc) if peak_alloc else None,
                    "peak_cuda_reserved_bytes": max(peak_res) if peak_res else None,
                }

            row = {
                "model_id": model_id,
                "architecture": config.architecture,
                "batch_size": int(batch_size),
                "sequence_length": int(seq_len),
                "skipped": False,
                "initialization_seconds": initialization_seconds,
                "device": str(torch_device),
                "precision": resolved_precision,
                "inference": aggregate("inference"),
                "forward_backward": aggregate("forward_backward"),
                "optimizer_step": aggregate("optimizer_step"),
                "memory": {
                    "cuda_measured": torch_device.type == "cuda",
                    "peak_cuda_allocated_bytes": (
                        aggregate("optimizer_step")["peak_cuda_allocated_bytes"]
                        if torch_device.type == "cuda" else None
                    ),
                    "peak_cuda_reserved_bytes": (
                        aggregate("optimizer_step")["peak_cuda_reserved_bytes"]
                        if torch_device.type == "cuda" else None
                    ),
                    "cpu_process_max_rss_bytes": (
                        _cpu_rss_bytes() if measure_memory else None
                    ),
                },
            }
            rows.append(row)
    return {
        "model": {
            "model_id": model_id,
            "architecture": config.architecture,
            "total_parameters": metadata["total_parameters"],
            "trainable_parameters": metadata["trainable_parameters"],
            "parameter_budget": metadata["parameter_budget"],
            "parameter_breakdown": parameter_breakdown(model),
            "layer_composition": metadata["layer_composition"],
            "title": metadata["title"],
        },
        "model_config": config.to_dict(),
        "environment": environment_info(),
        "device": str(torch_device),
        "precision": resolved_precision,
        "initialization_seconds": initialization_seconds,
        "measurements": rows,
    }


__all__ = ["benchmark_model"]
