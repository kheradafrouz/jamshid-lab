from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from architectures.common.deltanet import GatedDeltaNetCore


# ============================================================
# CUDA and environment
# ============================================================

def synchronize() -> None:
    torch.cuda.synchronize()


def cleanup_cuda() -> None:
    gc.collect()
    synchronize()
    torch.cuda.empty_cache()
    synchronize()


def mib(value: int | float) -> float:
    return float(value) / (1024 ** 2)


def environment_info() -> dict:
    import triton

    props = torch.cuda.get_device_properties(0)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_mb": mib(props.total_memory),
        "gpu_compute_capability": (
            f"{props.major}.{props.minor}"
        ),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python_cuda_available": torch.cuda.is_available(),
    }


# ============================================================
# Model creation and weight verification
# ============================================================

def make_model(
    backend: str,
    d_model: int,
    n_head: int,
    head_dim: int,
):
    return GatedDeltaNetCore(
        d_model=d_model,
        n_head=n_head,
        head_dim=head_dim,
        dropout=0.0,
        backend=backend,
    ).cuda().eval()


def create_identical_models(
    d_model: int,
    n_head: int,
    head_dim: int,
):
    reference = make_model(
        "reference", d_model, n_head, head_dim
    )

    triton = make_model(
        "triton", d_model, n_head, head_dim
    )

    triton.load_state_dict(
        reference.state_dict(),
        strict=True,
    )

    ref_state = reference.state_dict()
    tri_state = triton.state_dict()

    if ref_state.keys() != tri_state.keys():
        raise RuntimeError("Model state_dict keys differ.")

    mismatches = [
        name
        for name in ref_state
        if not torch.equal(ref_state[name], tri_state[name])
    ]

    if mismatches:
        raise RuntimeError(
            "Model weights differ: " + ", ".join(mismatches)
        )

    return reference, triton, len(ref_state)


# ============================================================
# Numerical comparison
# ============================================================

def compare_tensors(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    atol: float,
    rtol: float,
) -> dict:
    if reference is None or candidate is None:
        return {
            "available": False,
            "shape_match": False,
            "allclose": False,
            "max_abs": None,
            "relative_l2": None,
        }

    if reference.shape != candidate.shape:
        return {
            "available": True,
            "shape_match": False,
            "allclose": False,
            "max_abs": None,
            "relative_l2": None,
        }

    ref = reference.detach().float()
    cand = candidate.detach().float()

    if not torch.isfinite(ref).all() or not torch.isfinite(cand).all():
        return {
            "available": True,
            "shape_match": True,
            "allclose": False,
            "max_abs": None,
            "relative_l2": None,
        }

    diff = cand - ref

    max_abs = (
        diff.abs().max().item()
        if diff.numel()
        else 0.0
    )

    ref_norm = torch.linalg.vector_norm(ref)
    diff_norm = torch.linalg.vector_norm(diff)

    relative_l2 = (
        diff_norm / ref_norm.clamp_min(1e-12)
    ).item()

    return {
        "available": True,
        "shape_match": True,
        "allclose": torch.allclose(
            ref,
            cand,
            atol=atol,
            rtol=rtol,
        ),
        "max_abs": max_abs,
        "relative_l2": relative_l2,
    }


def validate_models(
    reference_model,
    triton_model,
    x_base: torch.Tensor,
    atol: float,
    rtol: float,
) -> dict:
    x_ref = x_base.detach().clone().requires_grad_(True)
    x_tri = x_base.detach().clone().requires_grad_(True)

    reference_model.zero_grad(set_to_none=True)
    triton_model.zero_grad(set_to_none=True)

    output_ref = reference_model(x_ref)
    output_tri = triton_model(x_tri)

    output_result = compare_tensors(
        output_ref, output_tri, atol, rtol
    )

    loss_ref = output_ref.float().square().mean()
    loss_tri = output_tri.float().square().mean()

    loss_ref.backward()
    loss_tri.backward()

    input_result = compare_tensors(
        x_ref.grad, x_tri.grad, atol, rtol
    )

    ref_parameters = dict(reference_model.named_parameters())
    tri_parameters = dict(triton_model.named_parameters())

    if ref_parameters.keys() != tri_parameters.keys():
        raise RuntimeError("Parameter names differ.")

    parameter_results = {}
    missing_gradients = []

    for name in ref_parameters:
        ref_grad = ref_parameters[name].grad
        tri_grad = tri_parameters[name].grad

        if ref_grad is None or tri_grad is None:
            if ref_grad is not None or tri_grad is not None:
                missing_gradients.append(name)

            parameter_results[name] = {
                "available": False,
                "shape_match": False,
                "allclose": False,
                "max_abs": None,
                "relative_l2": None,
            }
            continue

        parameter_results[name] = compare_tensors(
            ref_grad,
            tri_grad,
            atol,
            rtol,
        )

    failed_parameters = [
        name
        for name, result in parameter_results.items()
        if not result["allclose"]
    ]

    gradients_valid = (
        not failed_parameters
        and not missing_gradients
    )

    passed = (
        output_result["allclose"]
        and input_result["allclose"]
        and gradients_valid
    )

    result = {
        "passed": passed,
        "atol": atol,
        "rtol": rtol,
        "forward_output": output_result,
        "input_gradient": input_result,
        "parameter_gradients": parameter_results,
        "failed_parameters": failed_parameters,
        "missing_gradients": missing_gradients,
        "parameter_gradient_count": len(parameter_results),
    }

    del output_ref, output_tri
    del loss_ref, loss_tri
    del x_ref, x_tri

    reference_model.zero_grad(set_to_none=True)
    triton_model.zero_grad(set_to_none=True)

    cleanup_cuda()

    return result


# ============================================================
# Timing statistics
# ============================================================

def summarize_samples(samples: list[float]) -> dict:
    if not samples:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "stddev_ms": None,
            "min_ms": None,
            "max_ms": None,
            "samples_ms": [],
        }

    return {
        "count": len(samples),
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "stddev_ms": (
            statistics.stdev(samples)
            if len(samples) > 1
            else 0.0
        ),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


# ============================================================
# CUDA event timing
# ============================================================

def benchmark_forward(
    model,
    x: torch.Tensor,
    warmup: int,
    iterations: int,
) -> dict:
    def forward():
        with torch.no_grad():
            return model(x)

    for _ in range(warmup):
        result = forward()
        del result

    synchronize()

    samples = []

    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        result = forward()

        end.record()

        synchronize()

        samples.append(start.elapsed_time(end))

        del result

    return summarize_samples(samples)


def benchmark_forward_backward(
    model,
    x: torch.Tensor,
    warmup: int,
    iterations: int,
) -> dict:
    x.requires_grad_(True)

    def train_step():
        model.zero_grad(set_to_none=True)
        x.grad = None

        output = model(x)
        loss = output.float().square().mean()
        loss.backward()

        return loss

    for _ in range(warmup):
        result = train_step()
        del result

    model.zero_grad(set_to_none=True)
    x.grad = None
    synchronize()

    samples = []

    for _ in range(iterations):
        model.zero_grad(set_to_none=True)
        x.grad = None

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        result = train_step()

        end.record()

        synchronize()

        samples.append(start.elapsed_time(end))

        del result

    model.zero_grad(set_to_none=True)
    x.grad = None

    return summarize_samples(samples)


def benchmark_backward_only(
    model,
    x: torch.Tensor,
    warmup: int,
    iterations: int,
) -> dict:
    """
    Measure only the backward GPU work.

    The forward graph and loss are constructed BEFORE the start
    event. CUDA is synchronized before timing backward.

    This excludes forward GPU execution from the measured interval.
    It still includes backward kernel launches and backward GPU work.
    """

    x.requires_grad_(True)

    def prepare_graph():
        model.zero_grad(set_to_none=True)
        x.grad = None

        output = model(x)
        loss = output.float().square().mean()

        synchronize()

        return output, loss

    # Backward warm-up.
    for _ in range(warmup):
        output, loss = prepare_graph()
        loss.backward()

        del output, loss

        model.zero_grad(set_to_none=True)
        x.grad = None

    synchronize()

    samples = []

    for _ in range(iterations):
        output, loss = prepare_graph()

        # Forward is completed before this event.
        synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        loss.backward()

        end.record()

        synchronize()

        samples.append(start.elapsed_time(end))

        del output, loss

        model.zero_grad(set_to_none=True)
        x.grad = None

    return summarize_samples(samples)


# ============================================================
# Memory measurement
# ============================================================

def measure_memory(
    fn: Callable,
    cleanup: Callable,
    repeats: int,
) -> dict:
    """
    Each memory run starts with cleared gradients and a fresh
    CUDA allocation baseline.

    Reports peak allocated memory and additional allocated memory.
    """

    samples = []

    for _ in range(repeats):
        cleanup()
        cleanup_cuda()

        baseline = torch.cuda.memory_allocated()

        torch.cuda.reset_peak_memory_stats()

        result = fn()

        synchronize()

        peak = torch.cuda.max_memory_allocated()

        del result

        cleanup()
        synchronize()

        samples.append({
            "baseline_mb": mib(baseline),
            "peak_mb": mib(peak),
            "extra_mb": mib(max(0, peak - baseline)),
        })

    def summary(key: str) -> dict:
        values = [item[key] for item in samples]

        return {
            "mean_mb": statistics.mean(values),
            "median_mb": statistics.median(values),
            "min_mb": min(values),
            "max_mb": max(values),
            "samples_mb": values,
        }

    return {
        "baseline": summary("baseline_mb"),
        "peak": summary("peak_mb"),
        "extra": summary("extra_mb"),
        "repeats": repeats,
    }


def benchmark_memory_stages(
    model,
    x: torch.Tensor,
    repeats: int,
) -> dict:
    def clear():
        model.zero_grad(set_to_none=True)
        x.grad = None

    def forward_fn():
        with torch.no_grad():
            return model(x)

    def train_fn():
        clear()

        output = model(x)
        loss = output.float().square().mean()
        loss.backward()

        return loss

    forward_memory = measure_memory(
        forward_fn,
        cleanup=clear,
        repeats=repeats,
    )

    x.requires_grad_(True)

    train_memory = measure_memory(
        train_fn,
        cleanup=clear,
        repeats=repeats,
    )

    clear()

    return {
        "forward": forward_memory,
        "forward_backward": train_memory,
    }


# ============================================================
# One backend benchmark
# ============================================================

def run_backend(
    backend: str,
    model,
    x: torch.Tensor,
    warmup: int,
    iterations: int,
    memory_repeats: int,
) -> dict:
    cleanup = lambda: (
        model.zero_grad(set_to_none=True),
        setattr(x, "grad", None),
    )

    forward = benchmark_forward(
        model, x, warmup, iterations
    )

    cleanup()

    backward = benchmark_backward_only(
        model, x, warmup, iterations
    )

    cleanup()

    combined = benchmark_forward_backward(
        model, x, warmup, iterations
    )

    cleanup()

    memory = benchmark_memory_stages(
        model, x, memory_repeats
    )

    cleanup()
    cleanup_cuda()

    return {
        "backend": backend,
        "timing": {
            "forward": forward,
            "backward_only": backward,
            "forward_backward": combined,
        },
        "memory": memory,
    }


# ============================================================
# Result formatting
# ============================================================

def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"

    return f"{value:.{digits}f}"


def print_timing(name: str, result: dict) -> None:
    print(f"\n  {name}:")

    for key in (
        "mean_ms",
        "median_ms",
        "stddev_ms",
        "min_ms",
        "max_ms",
    ):
        print(f"    {key:<15}: {fmt(result[key])} ms")


def print_memory(name: str, result: dict) -> None:
    print(f"\n  {name}:")

    for metric in ("baseline", "peak", "extra"):
        item = result[metric]

        print(
            f"    {metric:<10}: "
            f"mean={item['mean_mb']:.2f} MB, "
            f"median={item['median_mb']:.2f} MB"
        )


def print_backend_result(result: dict) -> None:
    print(f"\nBackend: {result['backend']}")

    timing = result["timing"]
    memory = result["memory"]

    print_timing("Forward", timing["forward"])
    print_timing("Backward only", timing["backward_only"])
    print_timing(
        "Forward + Backward",
        timing["forward_backward"],
    )

    print_memory("Forward memory", memory["forward"])
    print_memory(
        "Forward + Backward memory",
        memory["forward_backward"],
    )


# ============================================================
# Per-case execution
# ============================================================

def run_case(
    batch_size: int,
    seq_len: int,
    args,
) -> dict:
    n_head = args.n_head
    head_dim = args.head_dim
    d_model = n_head * head_dim

    case = {
        "batch_size": batch_size,
        "sequence_length": seq_len,
        "n_head": n_head,
        "head_dim": head_dim,
        "d_model": d_model,
        "status": "running",
        "weight_verification": None,
        "validation": None,
        "backends": {},
        "errors": [],
    }

    reference_model = None
    triton_model = None
    x_base = None
    x_reference = None
    x_triton = None

    try:
        reference_model, triton_model, weight_count = (
            create_identical_models(
                d_model,
                n_head,
                head_dim,
            )
        )

        case["weight_verification"] = {
            "passed": True,
            "tensor_count": weight_count,
        }

        x_base = torch.randn(
            batch_size,
            seq_len,
            d_model,
            device="cuda",
            dtype=torch.float32,
        )

        print("\nNumerical validation...")

        validation = validate_models(
            reference_model,
            triton_model,
            x_base,
            args.atol,
            args.rtol,
        )

        case["validation"] = validation

        print(
            "  Validation:",
            "PASSED" if validation["passed"] else "FAILED",
        )

        if not validation["passed"] and not args.allow_mismatch:
            case["status"] = "validation_failed"
            return case

        x_reference = x_base.detach().clone()
        x_triton = x_base.detach().clone()

        del x_base
        x_base = None

        cleanup_cuda()

        for backend, model, x in (
            ("reference", reference_model, x_reference),
            ("triton", triton_model, x_triton),
        ):
            print(f"\nBenchmarking {backend}...")

            try:
                result = run_backend(
                    backend,
                    model,
                    x,
                    args.warmup,
                    args.iterations,
                    args.memory_repeats,
                )

                case["backends"][backend] = result

                print_backend_result(result)

            except torch.cuda.OutOfMemoryError as exc:
                case["backends"][backend] = {
                    "status": "oom",
                    "error": str(exc),
                }

                case["errors"].append({
                    "backend": backend,
                    "type": "CUDAOutOfMemoryError",
                    "message": str(exc),
                })

                print(f"  OOM: {exc}")

                cleanup_cuda()

            except Exception as exc:
                case["backends"][backend] = {
                    "status": "error",
                    "error": str(exc),
                }

                case["errors"].append({
                    "backend": backend,
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                })

                print(f"  ERROR: {exc}")

                cleanup_cuda()

        statuses = [
            result.get("status", "completed")
            for result in case["backends"].values()
        ]

        if len(case["backends"]) == 2 and all(
            status == "completed" for status in statuses
        ):
            case["status"] = "completed"
        elif case["backends"]:
            case["status"] = "partial"
        else:
            case["status"] = "failed"

        return case

    except torch.cuda.OutOfMemoryError as exc:
        case["status"] = "oom"
        case["errors"].append({
            "type": "CUDAOutOfMemoryError",
            "message": str(exc),
        })

        cleanup_cuda()
        return case

    except Exception as exc:
        case["status"] = "error"
        case["errors"].append({
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })

        cleanup_cuda()
        return case

    finally:
        del reference_model, triton_model
        del x_base, x_reference, x_triton
        cleanup_cuda()


# ============================================================
# Speedup and report generation
# ============================================================

def speedup(reference: dict, triton: dict, metric: str) -> dict:
    ref = reference["timing"][metric]
    tri = triton["timing"][metric]

    return {
        "mean": (
            ref["mean_ms"] / tri["mean_ms"]
            if tri["mean_ms"] > 0 else None
        ),
        "median": (
            ref["median_ms"] / tri["median_ms"]
            if tri["median_ms"] > 0 else None
        ),
    }


def add_comparisons(cases: list[dict]) -> None:
    for case in cases:
        reference = case["backends"].get("reference", {})
        triton = case["backends"].get("triton", {})

        if (
            reference.get("status", "completed") != "completed"
            or triton.get("status", "completed") != "completed"
        ):
            continue

        case["comparison"] = {
            "forward_speedup": speedup(
                reference, triton, "forward"
            ),
            "backward_speedup": speedup(
                reference, triton, "backward_only"
            ),
            "forward_backward_speedup": speedup(
                reference, triton, "forward_backward"
            ),
            "memory_difference_mb": {},
        }

        for stage in ("forward", "forward_backward"):
            ref_peak = reference["memory"][stage]["peak"]["median_mb"]
            tri_peak = triton["memory"][stage]["peak"]["median_mb"]

            ref_extra = reference["memory"][stage]["extra"]["median_mb"]
            tri_extra = triton["memory"][stage]["extra"]["median_mb"]

            case["comparison"]["memory_difference_mb"][stage] = {
                "peak": tri_peak - ref_peak,
                "extra": tri_extra - ref_extra,
            }


def csv_rows(cases: list[dict]) -> list[dict]:
    rows = []

    for case in cases:
        for backend in ("reference", "triton"):
            result = case["backends"].get(backend, {})

            row = {
                "batch_size": case["batch_size"],
                "sequence_length": case["sequence_length"],
                "n_head": case["n_head"],
                "head_dim": case["head_dim"],
                "d_model": case["d_model"],
                "case_status": case["status"],
                "backend": backend,
                "backend_status": result.get("status", "completed"),
                "validation_passed": (
                    case.get("validation", {}).get("passed")
                ),
            }

            for metric in (
                "forward",
                "backward_only",
                "forward_backward",
            ):
                timing = result.get("timing", {}).get(metric, {})

                for key in (
                    "mean_ms",
                    "median_ms",
                    "stddev_ms",
                    "min_ms",
                    "max_ms",
                ):
                    row[f"{metric}_{key}"] = timing.get(key)

            for stage in ("forward", "forward_backward"):
                memory = result.get("memory", {}).get(stage, {})

                for metric in ("baseline", "peak", "extra"):
                    values = memory.get(metric, {})

                    row[f"{stage}_{metric}_mean_mb"] = values.get(
                        "mean_mb"
                    )

                    row[f"{stage}_{metric}_median_mb"] = values.get(
                        "median_mb"
                    )

            rows.append(row)

    return rows


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    fieldnames = list(dict.fromkeys(
        key
        for row in rows
        for key in row.keys()
    ))

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def markdown_report(payload: dict) -> str:
    lines = []

    env = payload["environment"]
    config = payload["configuration"]

    lines.extend([
        "# GatedDeltaNet Triton Benchmark",
        "",
        f"- Timestamp: `{env['timestamp_utc']}`",
        f"- GPU: `{env['gpu']}`",
        f"- GPU memory: `{env['gpu_total_memory_mb']:.0f} MB`",
        f"- Compute capability: `{env['gpu_compute_capability']}`",
        f"- PyTorch: `{env['pytorch']}`",
        f"- CUDA: `{env['cuda']}`",
        f"- Triton: `{env['triton']}`",
        "",
        "## Configuration",
        "",
        f"- Warmup: `{config['warmup']}`",
        f"- Iterations: `{config['iterations']}`",
        f"- Memory repeats: `{config['memory_repeats']}`",
        f"- Batch sizes: `{config['batch_sizes']}`",
        f"- Sequence lengths: `{config['sequence_lengths']}`",
        f"- Heads: `{config['n_head']}`",
        f"- Head dimension: `{config['head_dim']}`",
        f"- Validation atol: `{config['atol']}`",
        f"- Validation rtol: `{config['rtol']}`",
        "",
        "## Results",
        "",
        "| B | T | Status | Validation | Backend | Forward mean (ms) | Forward median (ms) | Backward mean (ms) | F+B mean (ms) |",
        "|---:|---:|---|---|---|---:|---:|---:|---:|",
    ])

    for case in payload["cases"]:
        validation = case.get("validation")
        validation_status = (
            "PASS" if validation and validation["passed"]
            else "FAIL" if validation
            else "N/A"
        )

        for backend in ("reference", "triton"):
            result = case["backends"].get(backend, {})
            timing = result.get("timing", {})

            forward = timing.get("forward", {})
            backward = timing.get("backward_only", {})
            combined = timing.get("forward_backward", {})

            lines.append(
                "| {b} | {t} | {status} | {validation} | {backend} "
                "| {forward} | {forward_median} | {backward} | {combined} |".format(
                    b=case["batch_size"],
                    t=case["sequence_length"],
                    status=case["status"],
                    validation=validation_status,
                    backend=backend,
                    forward=fmt(forward.get("mean_ms")),
                    forward_median=fmt(forward.get("median_ms")),
                    backward=fmt(backward.get("mean_ms")),
                    combined=fmt(combined.get("mean_ms")),
                )
            )

    lines.extend([
        "",
        "## Speedup",
        "",
        "| B | T | Forward mean | Forward median | Backward mean | F+B mean |",
        "|---:|---:|---:|---:|---:|---:|",
    ])

    for case in payload["cases"]:
        comp = case.get("comparison")

        if not comp:
            continue

        lines.append(
            "| {b} | {t} | {f:.2f}x | {fm:.2f}x | {bw:.2f}x | {fb:.2f}x |".format(
                b=case["batch_size"],
                t=case["sequence_length"],
                f=comp["forward_speedup"]["mean"],
                fm=comp["forward_speedup"]["median"],
                bw=comp["backward_speedup"]["mean"],
                fb=comp["forward_backward_speedup"]["mean"],
            )
        )

    lines.extend([
        "",
        "## Memory",
        "",
        "| B | T | Backend | Forward peak median (MB) | Forward extra median (MB) | Training peak median (MB) | Training extra median (MB) |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ])

    for case in payload["cases"]:
        for backend in ("reference", "triton"):
            result = case["backends"].get(backend, {})
            memory = result.get("memory", {})

            fwd = memory.get("forward", {})
            train = memory.get("forward_backward", {})

            lines.append(
                "| {b} | {t} | {backend} | {fp} | {fe} | {tp} | {te} |".format(
                    b=case["batch_size"],
                    t=case["sequence_length"],
                    backend=backend,
                    fp=fmt(fwd.get("peak", {}).get("median_mb"), 2),
                    fe=fmt(fwd.get("extra", {}).get("median_mb"), 2),
                    tp=fmt(train.get("peak", {}).get("median_mb"), 2),
                    te=fmt(train.get("extra", {}).get("median_mb"), 2),
                )
            )

    lines.extend([
        "",
        "## Numerical validation",
        "",
    ])

    for case in payload["cases"]:
        validation = case.get("validation")

        lines.append(
            f"### B={case['batch_size']}, T={case['sequence_length']}"
        )

        if not validation:
            lines.append("- Validation unavailable.")
            continue

        lines.append(
            f"- Overall: **{'PASS' if validation['passed'] else 'FAIL'}**"
        )

        for name in ("forward_output", "input_gradient"):
            item = validation[name]

            lines.append(
                f"- {name}: {'PASS' if item['allclose'] else 'FAIL'}, "
                f"max abs = `{item['max_abs']}`, "
                f"relative L2 = `{item['relative_l2']}`"
            )

        lines.append(
            f"- Parameter gradients checked: "
            f"`{validation['parameter_gradient_count']}`"
        )

        if validation["failed_parameters"]:
            lines.append(
                "- Failed parameters: "
                + ", ".join(
                    f"`{name}`"
                    for name in validation["failed_parameters"]
                )
            )

    lines.extend([
        "",
        "## Measurement methodology",
        "",
        "- Forward: CUDA events around forward execution.",
        "- Backward only: forward graph is constructed and synchronized before the start event; only backward execution is timed.",
        "- Forward + Backward: CUDA events around the complete training step.",
        "- Each timing sample is individually synchronized.",
        "- Timing reports mean, median, standard deviation, minimum, and maximum.",
        "- Memory is measured after clearing model and input gradients.",
        "- Peak memory uses `torch.cuda.max_memory_allocated()`.",
        "- Extra memory is peak allocated minus baseline allocated.",
        "- OOM and runtime failures are recorded per backend and do not stop later cases.",
        "",
    ])

    return "\n".join(lines)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extended GatedDeltaNet benchmark."
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )

    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=[128, 256, 512, 1024, 2048],
    )

    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)

    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--memory-repeats", type=int, default=3)

    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)

    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/reports/triton"),
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if args.iterations < 1:
        raise ValueError("iterations must be >= 1.")

    if args.warmup < 0:
        raise ValueError("warmup must be >= 0.")

    if args.memory_repeats < 1:
        raise ValueError("memory-repeats must be >= 1.")

    if any(size < 1 for size in args.batch_sizes + args.seq_lens):
        raise ValueError("Batch sizes and sequence lengths must be positive.")

    if args.atol < 0 or args.rtol < 0:
        raise ValueError("atol and rtol must be non-negative.")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    environment = environment_info()

    configuration = {
        "batch_sizes": args.batch_sizes,
        "sequence_lengths": args.seq_lens,
        "n_head": args.n_head,
        "head_dim": args.head_dim,
        "d_model": args.n_head * args.head_dim,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "memory_repeats": args.memory_repeats,
        "atol": args.atol,
        "rtol": args.rtol,
        "allow_mismatch": args.allow_mismatch,
    }

    print("=" * 70)
    print("GatedDeltaNet Extended Benchmark")
    print("=" * 70)
    print(f"GPU: {environment['gpu']}")
    print(f"PyTorch: {environment['pytorch']}")
    print(f"CUDA: {environment['cuda']}")
    print(f"Triton: {environment['triton']}")
    print(f"Output: {output_dir}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Sequence lengths: {args.seq_lens}")
    print(f"Warmup: {args.warmup}")
    print(f"Iterations: {args.iterations}")
    print(f"Memory repeats: {args.memory_repeats}")

    cases = []

    total = len(args.batch_sizes) * len(args.seq_lens)
    current = 0

    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            current += 1

            print("\n" + "#" * 70)
            print(
                f"CASE {current}/{total}: "
                f"B={batch_size}, T={seq_len}"
            )
            print("#" * 70)

            case = run_case(
                batch_size,
                seq_len,
                args,
            )

            cases.append(case)

            print(f"\nCase status: {case['status']}")

    add_comparisons(cases)

    payload = {
        "schema_version": "1.0",
        "benchmark": "GatedDeltaNet Reference vs Triton",
        "environment": environment,
        "configuration": configuration,
        "summary": {
            "total_cases": len(cases),
            "completed_cases": sum(
                case["status"] == "completed"
                for case in cases
            ),
            "failed_cases": sum(
                case["status"] in ("failed", "error", "oom")
                for case in cases
            ),
            "partial_cases": sum(
                case["status"] in (
                    "partial",
                    "validation_failed",
                )
                for case in cases
            ),
        },
        "cases": cases,
    }

    json_path = output_dir / "benchmark.json"
    csv_path = output_dir / "benchmark.csv"
    md_path = output_dir / "benchmark.md"

    write_json(json_path, payload)
    write_csv(csv_path, csv_rows(cases))

    md_path.write_text(
        markdown_report(payload),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("Benchmark finished")
    print("=" * 70)

    print(f"Completed cases: {payload['summary']['completed_cases']}")
    print(f"Partial cases:   {payload['summary']['partial_cases']}")
    print(f"Failed cases:    {payload['summary']['failed_cases']}")

    print("\nReports:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")
    print(f"  MD:   {md_path}")


if __name__ == "__main__":
    main()
