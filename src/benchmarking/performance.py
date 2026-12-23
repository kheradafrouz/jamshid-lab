"""Model performance benchmarking.

Measurement modes
------------------
- inference:
    Forward pass only, evaluation mode, without autograd.
- forward_backward:
    Training forward pass, next-token loss, and backward pass.
- optimizer_step:
    Complete training step, including AdamW parameter updates.

Platform support
----------------
Windows, Linux, and macOS.

Memory measurement uses:
- CUDA peak allocation/reservation statistics on NVIDIA GPUs.
- resource.getrusage on Unix-like systems.
- psutil peak working-set information on Windows when available.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable

import torch

try:
    import resource
except ImportError:  # Windows
    resource = None

try:
    import psutil
except ImportError:  # Optional dependency
    psutil = None

from architectures.common.losses import next_token_loss
from core.config.base import ModelConfig
from core.experiment import environment_info
from core.model_factory import (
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
    """Synchronize CUDA operations before measuring elapsed time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cpu_rss_bytes() -> int | None:
    """Return the process peak resident memory in bytes when available.

    Unix:
        resource.getrusage().ru_maxrss

    Windows:
        psutil's peak_wset, when available.

    Returns None if the platform or installed dependencies do not
    provide a reliable peak RSS measurement.
    """
    if resource is not None:
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)

            # Linux and other common Unix systems: KiB.
            # macOS: bytes.
            import sys

            multiplier = 1 if sys.platform == "darwin" else 1024
            return int(usage.ru_maxrss * multiplier)

        except (OSError, ValueError):
            pass

    if psutil is not None:
        try:
            memory = psutil.Process().memory_info()

            # Windows exposes peak working set through peak_wset.
            peak_working_set = getattr(memory, "peak_wset", None)

            if peak_working_set is not None:
                return int(peak_working_set)

        except (OSError, ValueError):
            pass

    return None


def _measure(
    mode: str,
    device: torch.device,
    warmup: int,
    iterations: int,
    tokens_per_iter: int,
    step_fn: Callable[[], None],
    autocast: Any,
    *,
    measure_memory: bool = True,
) -> dict[str, Any]:
    """Measure one benchmark mode.

    Warmup iterations are excluded from timing.
    CUDA synchronization prevents asynchronous execution from
    producing inaccurate measurements.
    """

    # Warmup
    with autocast:
        for _ in range(warmup):
            step_fn()

    _synchronize(device)

    if measure_memory and device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Timed execution
    started = time.perf_counter()

    with autocast:
        for _ in range(iterations):
            step_fn()

    _synchronize(device)

    elapsed = time.perf_counter() - started

    # Memory measurements
    peak_alloc = None
    peak_reserved = None

    if measure_memory and device.type == "cuda":
        peak_alloc = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))

    total_tokens = tokens_per_iter * iterations

    return {
        "mode": mode,
        "iterations": iterations,
        "warmup_iterations": warmup,
        "total_seconds": elapsed,
        "latency_ms_per_iteration": (
            elapsed / iterations * 1000.0
        ),
        "tokens_per_second": total_tokens / max(elapsed, 1e-9),
        "peak_cuda_allocated_bytes": peak_alloc,
        "peak_cuda_reserved_bytes": peak_reserved,
    }


def _aggregate_measurements(
    measurements: list[dict[str, Any]],
    mode: str,
    iterations: int,
    warmup_iterations: int,
    repetitions: int,
) -> dict[str, Any]:
    """Aggregate repeated measurements using median and mean."""

    infos = [measurement[mode] for measurement in measurements]

    tokens_per_second = [
        item["tokens_per_second"] for item in infos
    ]

    latencies = [
        item["latency_ms_per_iteration"] for item in infos
    ]

    peak_alloc = [
        item["peak_cuda_allocated_bytes"]
        for item in infos
        if item["peak_cuda_allocated_bytes"] is not None
    ]

    peak_reserved = [
        item["peak_cuda_reserved_bytes"]
        for item in infos
        if item["peak_cuda_reserved_bytes"] is not None
    ]

    return {
        "mode": mode,
        "tokens_per_second_median": statistics.median(
            tokens_per_second
        ),
        "tokens_per_second_mean": statistics.fmean(
            tokens_per_second
        ),
        "latency_ms_per_iteration_median": statistics.median(
            latencies
        ),
        "iterations": int(iterations),
        "warmup_iterations": int(warmup_iterations),
        "repetitions": int(repetitions),
        "tokens_per_second_runs": tokens_per_second,
        "latency_ms_runs": latencies,
        "peak_cuda_allocated_bytes": (
            max(peak_alloc) if peak_alloc else None
        ),
        "peak_cuda_reserved_bytes": (
            max(peak_reserved) if peak_reserved else None
        ),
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
    """Benchmark a model configuration across batch sizes and sequence lengths."""

    # ---------------------------------------------------------
    # Input validation
    # ---------------------------------------------------------

    if measurement_iterations <= 0:
        raise ValueError("measurement_iterations must be positive")

    if warmup_iterations < 0:
        raise ValueError("warmup_iterations cannot be negative")

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")

    if not batch_sizes or not sequence_lengths:
        raise ValueError(
            "batch_sizes and sequence_lengths cannot be empty"
        )

    if any(int(size) <= 0 for size in batch_sizes):
        raise ValueError("All batch sizes must be positive")

    if any(int(length) <= 0 for length in sequence_lengths):
        raise ValueError("All sequence lengths must be positive")

    # ---------------------------------------------------------
    # Environment initialization
    # ---------------------------------------------------------

    torch_device = resolve_device(str(device))

    resolved_precision = resolve_precision(
        precision,
        torch_device,
    )

    autocast = make_autocast_context(
        resolved_precision,
        torch_device,
    )

    set_seed(seed)

    # ---------------------------------------------------------
    # Model initialization
    # ---------------------------------------------------------

    init_started = time.perf_counter()

    model = create_model(config)

    initialization_seconds = (
        time.perf_counter() - init_started
    )

    model.to(torch_device)

    metadata = model_metadata(model, config)

    # ---------------------------------------------------------
    # Benchmark configurations
    # ---------------------------------------------------------

    rows: list[dict[str, Any]] = []

    for batch_size in batch_sizes:
        batch_size = int(batch_size)

        for seq_len in sequence_lengths:
            seq_len = int(seq_len)

            # Skip unsupported sequence lengths.
            if seq_len > config.context_length:
                rows.append({
                    "model_id": model_id,
                    "architecture": config.architecture,
                    "batch_size": batch_size,
                    "sequence_length": seq_len,
                    "skipped": True,
                    "skip_reason": (
                        f"sequence length {seq_len} exceeds "
                        f"context_length {config.context_length}"
                    ),
                })
                continue

            # -------------------------------------------------
            # Input generation
            # -------------------------------------------------

            set_seed(seed)

            x = torch.randint(
                0,
                config.vocab_size,
                (batch_size, seq_len),
                device=torch_device,
            )

            y = torch.randint(
                0,
                config.vocab_size,
                (batch_size, seq_len),
                device=torch_device,
            )

            tokens_per_iter = batch_size * seq_len

            # -------------------------------------------------
            # Optimizer
            # -------------------------------------------------

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-4,
                weight_decay=0.0,
            )

            # -------------------------------------------------
            # Measurement functions
            # -------------------------------------------------

            def inference_step() -> None:
                with torch.inference_mode():
                    model(x)

            def forward_backward_step() -> None:
                model.zero_grad(set_to_none=True)

                logits = model(x)["logits"]

                loss = next_token_loss(logits, y)

                loss.backward()

            def optimizer_step() -> None:
                model.zero_grad(set_to_none=True)

                logits = model(x)["logits"]

                loss = next_token_loss(logits, y)

                loss.backward()

                optimizer.step()

            # -------------------------------------------------
            # Execute repetitions
            # -------------------------------------------------

            per_rep: list[dict[str, Any]] = []

            was_training = model.training

            try:
                for _ in range(repetitions):

                    # Inference benchmark
                    model.eval()

                    inf = _measure(
                        "inference",
                        torch_device,
                        warmup_iterations,
                        measurement_iterations,
                        tokens_per_iter,
                        inference_step,
                        autocast,
                        measure_memory=measure_memory,
                    )

                    # Forward + backward benchmark
                    model.train()

                    fb = _measure(
                        "forward_backward",
                        torch_device,
                        warmup_iterations,
                        measurement_iterations,
                        tokens_per_iter,
                        forward_backward_step,
                        autocast,
                        measure_memory=measure_memory,
                    )

                    # Clear leftover gradients.
                    model.zero_grad(set_to_none=True)

                    # Complete optimizer benchmark
                    opt = _measure(
                        "optimizer_step",
                        torch_device,
                        warmup_iterations,
                        measurement_iterations,
                        tokens_per_iter,
                        optimizer_step,
                        autocast,
                        measure_memory=measure_memory,
                    )

                    per_rep.append({
                        "inference": inf,
                        "forward_backward": fb,
                        "optimizer_step": opt,
                    })

            finally:
                # Restore the original model training state.
                model.train(was_training)

            # -------------------------------------------------
            # Aggregate results
            # -------------------------------------------------

            inference_results = _aggregate_measurements(
                per_rep,
                "inference",
                measurement_iterations,
                warmup_iterations,
                repetitions,
            )

            forward_backward_results = _aggregate_measurements(
                per_rep,
                "forward_backward",
                measurement_iterations,
                warmup_iterations,
                repetitions,
            )

            optimizer_results = _aggregate_measurements(
                per_rep,
                "optimizer_step",
                measurement_iterations,
                warmup_iterations,
                repetitions,
            )

            # -------------------------------------------------
            # Memory information
            # -------------------------------------------------

            row = {
                "model_id": model_id,
                "architecture": config.architecture,
                "batch_size": batch_size,
                "sequence_length": seq_len,
                "skipped": False,
                "initialization_seconds": initialization_seconds,
                "device": str(torch_device),
                "precision": resolved_precision,

                "inference": inference_results,
                "forward_backward": forward_backward_results,
                "optimizer_step": optimizer_results,

                "memory": {
                    "cuda_measured": (
                        measure_memory
                        and torch_device.type == "cuda"
                    ),
                    "peak_cuda_allocated_bytes": (
                        optimizer_results[
                            "peak_cuda_allocated_bytes"
                        ]
                    ),
                    "peak_cuda_reserved_bytes": (
                        optimizer_results[
                            "peak_cuda_reserved_bytes"
                        ]
                    ),
                    "cpu_process_max_rss_bytes": (
                        _cpu_rss_bytes()
                        if measure_memory
                        else None
                    ),
                },
            }

            rows.append(row)

    # ---------------------------------------------------------
    # Final report
    # ---------------------------------------------------------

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
