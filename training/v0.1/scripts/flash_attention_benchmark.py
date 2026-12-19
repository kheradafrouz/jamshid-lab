
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile, record_function


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 24
NUM_HEADS = 8
SEQ_LENGTH = 512
HEAD_DIM = 32

DTYPE = torch.float16
DROPOUT = 0.1
IS_CAUSAL = True

WARMUP_STEPS = 30
BENCHMARK_STEPS = 100

DEVICE = torch.device("cuda")

OUTPUT_PATH = Path(__file__).parent / "flash_attention_benchmark.json"


# ============================================================
# Environment
# ============================================================

def print_environment() -> None:
    print("=" * 65)
    print("JAMSHID - SDPA BACKEND BENCHMARK")
    print("=" * 65)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(
        "Flash available:",
        torch.backends.cuda.is_flash_attention_available(),
    )
    print(
        "BF16 supported:",
        torch.cuda.is_bf16_supported(),
    )

    print("\nConfiguration:")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Heads: {NUM_HEADS}")
    print(f"Sequence length: {SEQ_LENGTH}")
    print(f"Head dimension: {HEAD_DIM}")
    print(f"Dtype: {DTYPE}")
    print(f"Dropout: {DROPOUT}")
    print(f"Causal: {IS_CAUSAL}")
    print(f"Warmup steps: {WARMUP_STEPS}")
    print(f"Benchmark steps: {BENCHMARK_STEPS}")


# ============================================================
# Input tensors
# ============================================================

def create_inputs():
    shape = (
        BATCH_SIZE,
        NUM_HEADS,
        SEQ_LENGTH,
        HEAD_DIM,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    q = torch.randn(
        shape,
        device=DEVICE,
        dtype=DTYPE,
        requires_grad=True,
    )

    k = torch.randn(
        shape,
        device=DEVICE,
        dtype=DTYPE,
        requires_grad=True,
    )

    v = torch.randn(
        shape,
        device=DEVICE,
        dtype=DTYPE,
        requires_grad=True,
    )

    return q, k, v


# ============================================================
# SDPA execution
# ============================================================

def run_sdpa(q, k, v, backend: str):
    if backend == "automatic":
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=DROPOUT,
            is_causal=IS_CAUSAL,
        )

    if backend == "flash":
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=DROPOUT,
                is_causal=IS_CAUSAL,
            )

    raise ValueError(f"Unknown backend: {backend}")


def training_step(q, k, v, backend: str):
    q.grad = None
    k.grad = None
    v.grad = None

    output = run_sdpa(q, k, v, backend)

    loss = output.float().square().mean()
    loss.backward()

    return output, loss


# ============================================================
# Benchmark
# ============================================================

def benchmark_backend(backend: str) -> dict:
    print(f"\n{'=' * 65}")
    print(f"BENCHMARK: {backend.upper()}")
    print("=" * 65)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    q, k, v = create_inputs()

    # Warmup
    print("Running warmup...")

    for _ in range(WARMUP_STEPS):
        training_step(q, k, v, backend)

    torch.cuda.synchronize()

    # Benchmark using CUDA events
    forward_events = []
    backward_events = []

    print("Running benchmark...")

    for _ in range(BENCHMARK_STEPS):
        q.grad = None
        k.grad = None
        v.grad = None

        start_forward = torch.cuda.Event(enable_timing=True)
        end_forward = torch.cuda.Event(enable_timing=True)
        end_backward = torch.cuda.Event(enable_timing=True)

        start_forward.record()

        output = run_sdpa(q, k, v, backend)

        end_forward.record()

        loss = output.float().square().mean()
        loss.backward()

        end_backward.record()

        forward_events.append(
            (start_forward, end_forward)
        )

        backward_events.append(
            (end_forward, end_backward)
        )

    torch.cuda.synchronize()

    forward_ms = sum(
        start.elapsed_time(end)
        for start, end in forward_events
    )

    backward_ms = sum(
        start.elapsed_time(end)
        for start, end in backward_events
    )

    total_ms = forward_ms + backward_ms

    positions = (
        BENCHMARK_STEPS
        * BATCH_SIZE
        * SEQ_LENGTH
    )

    total_seconds = total_ms / 1000.0
    positions_per_second = positions / total_seconds

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
    )

    gradients_finite = all(
        tensor.grad is not None
        and torch.isfinite(tensor.grad).all().item()
        for tensor in (q, k, v)
    )

    output_finite = torch.isfinite(output).all().item()
    loss_value = loss.item()

    result = {
        "backend": backend,
        "forward_ms_total": forward_ms,
        "backward_ms_total": backward_ms,
        "total_ms": total_ms,
        "forward_ms_per_step": forward_ms / BENCHMARK_STEPS,
        "backward_ms_per_step": backward_ms / BENCHMARK_STEPS,
        "total_ms_per_step": total_ms / BENCHMARK_STEPS,
        "positions_per_second": positions_per_second,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "output_finite": bool(output_finite),
        "gradients_finite": bool(gradients_finite),
        "loss": loss_value,
    }

    print(f"Forward: {result['forward_ms_per_step']:.4f} ms/step")
    print(f"Backward: {result['backward_ms_per_step']:.4f} ms/step")
    print(f"Total: {result['total_ms_per_step']:.4f} ms/step")

    print(
        f"Throughput: "
        f"{positions_per_second:,.0f} positions/sec"
    )

    print(f"Peak allocated: {peak_allocated:.2f} MiB")
    print(f"Peak reserved: {peak_reserved:.2f} MiB")
    print(f"Output finite: {output_finite}")
    print(f"Gradients finite: {gradients_finite}")

    del q, k, v, output, loss
    gc.collect()

    return result


# ============================================================
# Profiler: identify actual SDPA kernel
# ============================================================

def profile_backend(backend: str) -> list:
    print(f"\n{'=' * 65}")
    print(f"PROFILER: {backend.upper()}")
    print("=" * 65)

    q, k, v = create_inputs()

    # Warmup before profiling
    for _ in range(5):
        training_step(q, k, v, backend)

    torch.cuda.synchronize()

    activities = [
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ]

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=False,
    ) as prof:

        with record_function(f"jamshid_{backend}_training_step"):
            training_step(q, k, v, backend)

    torch.cuda.synchronize()

    matching_events = []

    for event in prof.key_averages():
        name = event.key.lower()

        if (
            "scaled_dot_product" in name
            or "flash_attention" in name
            or "efficient_attention" in name
        ):
            cuda_time = getattr(
                event,
                "self_cuda_time_total",
                0.0,
            )

            item = {
                "operator": event.key,
                "calls": event.count,
                "self_cuda_time_us": cuda_time,
            }

            matching_events.append(item)

            print(
                f"{event.key:<65} "
                f"calls={event.count:<4} "
                f"CUDA={cuda_time:.2f} us"
            )

    if not matching_events:
        print("No matching SDPA operators found.")

    del q, k, v
    gc.collect()

    return matching_events


# ============================================================
# Main
# ============================================================

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print_environment()

    results = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "benchmarks": {},
        "profiles": {},
    }

    # Automatic first, then forced Flash
    for backend in ("automatic", "flash"):
        try:
            results["benchmarks"][backend] = (
                benchmark_backend(backend)
            )
        except Exception as exc:
            print(f"\n{backend.upper()} FAILED:")
            print(f"{type(exc).__name__}: {exc}")

            results["benchmarks"][backend] = {
                "error": f"{type(exc).__name__}: {exc}"
            }

    # Profile both modes independently
    for backend in ("automatic", "flash"):
        try:
            results["profiles"][backend] = (
                profile_backend(backend)
            )
        except Exception as exc:
            print(f"\n{backend.upper()} PROFILER FAILED:")
            print(f"{type(exc).__name__}: {exc}")

            results["profiles"][backend] = {
                "error": f"{type(exc).__name__}: {exc}"
            }

    # Comparison
    automatic = results["benchmarks"].get("automatic", {})
    flash = results["benchmarks"].get("flash", {})

    if (
        "total_ms_per_step" in automatic
        and "total_ms_per_step" in flash
    ):
        auto_time = automatic["total_ms_per_step"]
        flash_time = flash["total_ms_per_step"]

        speedup = auto_time / flash_time

        results["comparison"] = {
            "automatic_over_flash_speedup": speedup,
            "flash_faster": flash_time < auto_time,
        }

        print("\n" + "=" * 65)
        print("COMPARISON")
        print("=" * 65)

        print(f"Automatic: {auto_time:.4f} ms/step")
        print(f"Forced Flash: {flash_time:.4f} ms/step")
        print(f"Speedup: {speedup:.3f}x")

    OUTPUT_PATH.write_text(
        json.dumps(
            results,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print("=" * 65)
    print(f"Report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
