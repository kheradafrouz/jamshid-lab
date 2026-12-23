from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from architectures.common.kernels.mamba.autograd import (
    selective_scan_triton,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Triton Mamba autograd."
    )

    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--inner-dim", type=int, default=512)
    parser.add_argument("--state-dim", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=64)

    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/reports/mamba_triton_autograd_benchmark.json"),
    )

    return parser.parse_args()


def make_inputs(args, device):
    BATCH = args.batch_size
    SEQ = args.seq_len
    INNER = args.inner_dim
    STATE = args.state_dim

    x = torch.randn(
        BATCH, SEQ, INNER,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    dt = torch.sigmoid(
        torch.randn(
            BATCH, SEQ, INNER,
            device=device,
            dtype=torch.float32,
        )
    ).detach().requires_grad_(True)

    A_log = torch.randn(
        INNER, STATE,
        device=device,
        dtype=torch.float32,
    ).clamp(-3.0, 1.0).detach().requires_grad_(True)

    B = torch.randn(
        BATCH, SEQ, STATE,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    C = torch.randn(
        BATCH, SEQ, STATE,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    D = torch.randn(
        INNER,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    return x, dt, A_log, B, C, D


def measure_one_iteration(args, device):
    inputs = make_inputs(args, device)

    torch.cuda.synchronize()

    # -------------------------------------------------
    # Forward
    # -------------------------------------------------

    torch.cuda.reset_peak_memory_stats(device)

    forward_start = torch.cuda.Event(enable_timing=True)
    forward_end = torch.cuda.Event(enable_timing=True)

    forward_start.record()

    y = selective_scan_triton(
        *inputs,
        chunk_size=args.chunk_size,
    )

    forward_end.record()
    torch.cuda.synchronize()

    forward_ms = forward_start.elapsed_time(forward_end)

    forward_peak_allocated = (
        torch.cuda.max_memory_allocated(device)
    )
    forward_peak_reserved = (
        torch.cuda.max_memory_reserved(device)
    )

    # Memory currently retained by inputs, output and checkpoints.
    allocated_before_backward = torch.cuda.memory_allocated(device)
    reserved_before_backward = torch.cuda.memory_reserved(device)

    # -------------------------------------------------
    # Backward
    # -------------------------------------------------

    torch.cuda.reset_peak_memory_stats(device)

    backward_start = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)

    loss = y.sum()

    backward_start.record()
    loss.backward()
    backward_end.record()

    torch.cuda.synchronize()

    backward_ms = backward_start.elapsed_time(backward_end)

    backward_peak_allocated = (
        torch.cuda.max_memory_allocated(device)
    )
    backward_peak_reserved = (
        torch.cuda.max_memory_reserved(device)
    )

    backward_incremental_allocated = max(
        0,
        backward_peak_allocated - allocated_before_backward,
    )

    backward_incremental_reserved = max(
        0,
        backward_peak_reserved - reserved_before_backward,
    )

    result = {
        "forward_ms": forward_ms,
        "backward_ms": backward_ms,
        "forward_peak_allocated_mb": (
            forward_peak_allocated / 1024**2
        ),
        "forward_peak_reserved_mb": (
            forward_peak_reserved / 1024**2
        ),
        "allocated_before_backward_mb": (
            allocated_before_backward / 1024**2
        ),
        "backward_peak_allocated_mb": (
            backward_peak_allocated / 1024**2
        ),
        "backward_incremental_allocated_mb": (
            backward_incremental_allocated / 1024**2
        ),
        "backward_peak_reserved_mb": (
            backward_peak_reserved / 1024**2
        ),
        "backward_incremental_reserved_mb": (
            backward_incremental_reserved / 1024**2
        ),
    }

    del loss, y, inputs
    gc.collect()

    return result


def summarize(values):
    keys = values[0].keys()
    summary = {}

    for key in keys:
        samples = [item[key] for item in values]

        summary[key] = {
            "mean": statistics.mean(samples),
            "min": min(samples),
            "max": max(samples),
        }

    return summary


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if args.iterations < 1:
        raise ValueError("iterations must be >= 1")

    if args.warmup < 0:
        raise ValueError("warmup must be >= 0")

    if args.chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    device = torch.device("cuda")

    print("=" * 65)
    print("Mamba Triton Autograd Benchmark")
    print("=" * 65)

    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")

    print("\nConfiguration:")
    print(f"Batch: {args.batch_size}")
    print(f"Sequence: {args.seq_len}")
    print(f"Inner: {args.inner_dim}")
    print(f"State: {args.state_dim}")
    print(f"Chunk: {args.chunk_size}")
    print(f"Warmup: {args.warmup}")
    print(f"Iterations: {args.iterations}")

    print("\nWarmup...")

    for i in range(args.warmup):
        print(f"  Warmup {i + 1}/{args.warmup}")

        result = measure_one_iteration(args, device)
        del result

        gc.collect()
        torch.cuda.empty_cache()

    print("\nBenchmarking...")

    results = []

    for i in range(args.iterations):
        print(f"  Iteration {i + 1}/{args.iterations}")

        result = measure_one_iteration(args, device)
        results.append(result)

        print(
            f"    Forward:  {result['forward_ms']:.3f} ms"
        )
        print(
            f"    Backward: {result['backward_ms']:.3f} ms"
        )
        print(
            "    Backward incremental allocated: "
            f"{result['backward_incremental_allocated_mb']:.2f} MB"
        )

        gc.collect()
        torch.cuda.empty_cache()

    summary = summarize(results)

    forward_mean = summary["forward_ms"]["mean"]
    backward_mean = summary["backward_ms"]["mean"]

    report = {
        "tool": "mamba-triton-autograd-benchmark",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "configuration": {
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "inner_dim": args.inner_dim,
            "state_dim": args.state_dim,
            "chunk_size": args.chunk_size,
            "dtype": "float32",
            "warmup": args.warmup,
            "iterations": args.iterations,
        },
        "results": results,
        "summary": summary,
        "derived": {
            "backward_forward_ratio": (
                backward_mean / forward_mean
                if forward_mean > 0 else None
            ),
            "forward_backward_total_ms": (
                forward_mean + backward_mean
            ),
        },
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    print(f"Forward mean:  {forward_mean:.3f} ms")
    print(f"Backward mean: {backward_mean:.3f} ms")

    print(
        "Backward / Forward: "
        f"{report['derived']['backward_forward_ratio']:.2f}x"
    )

    print(
        "Forward peak allocated: "
        f"{summary['forward_peak_allocated_mb']['mean']:.2f} MB"
    )

    print(
        "Backward incremental allocated: "
        f"{summary['backward_incremental_allocated_mb']['mean']:.2f} MB"
    )

    print(f"\nReport saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
