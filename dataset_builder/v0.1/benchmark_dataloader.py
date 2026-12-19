
from __future__ import annotations

import gc
import json
import logging
import time

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from jamshid_dataloader import (
    DATA_DIR,
    BATCH_SIZE,
    RANDOM_SEED,
    JamshidU13Dataset,
    collate_token_windows,
    load_metadata,
)


# ============================================================
# Configuration
# ============================================================

OUTPUT_PATH = DATA_DIR / "dataloader_benchmark.json"

WORKER_CONFIGS = [0, 1, 2, 4]

BATCH_SIZE = 8

WARMUP_BATCHES = 40
MEASURE_BATCHES = 800

CONTEXT_LENGTH = 512

PREFETCH_FACTOR = 2

PIN_MEMORY = torch.cuda.is_available()

SEED = 42


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("jamshid.benchmark")


# ============================================================
# Benchmark
# ============================================================

def benchmark_workers(
    workers: int,
    manifest: dict,
) -> dict:

    logger.info("=" * 70)
    logger.info("BENCHMARK: num_workers=%d", workers)
    logger.info("=" * 70)

    info = manifest["splits"]["train"]

    dataset = JamshidU13Dataset(
        path=DATA_DIR / info["file"],
        token_count=info["total_tokens"],
        context_length=CONTEXT_LENGTH,
        stride=CONTEXT_LENGTH,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    kwargs = {
        "dataset": dataset,
        "batch_size": BATCH_SIZE,
        "shuffle": True,
        "drop_last": True,
        "num_workers": workers,
        "pin_memory": PIN_MEMORY,
        "collate_fn": collate_token_windows,
        "generator": generator,
    }

    if workers > 0:
        kwargs.update({
            "persistent_workers": True,
            "prefetch_factor": PREFETCH_FACTOR,
        })

    loader = DataLoader(**kwargs)

    # --------------------------------------------------------
    # Iterator startup
    # --------------------------------------------------------

    startup_begin = time.perf_counter()

    iterator = iter(loader)

    startup_seconds = (
        time.perf_counter() - startup_begin
    )

    logger.info(
        "Iterator startup: %.4f seconds",
        startup_seconds,
    )

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    logger.info(
        "Warm-up: %d batches",
        WARMUP_BATCHES,
    )

    warmup_begin = time.perf_counter()

    warmup_count = 0

    for _ in range(WARMUP_BATCHES):

        try:
            x, y = next(iterator)

        except StopIteration:
            break

        if (
            x.shape != (BATCH_SIZE, CONTEXT_LENGTH)
            or y.shape != (BATCH_SIZE, CONTEXT_LENGTH)
        ):
            raise RuntimeError(
                "Invalid batch shape during warm-up."
            )

        warmup_count += 1

    warmup_seconds = (
        time.perf_counter() - warmup_begin
    )

    if warmup_count != WARMUP_BATCHES:

        raise RuntimeError(
            "Not enough batches for warm-up."
        )

    logger.info(
        "Warm-up completed: %.4f seconds",
        warmup_seconds,
    )

    # --------------------------------------------------------
    # Measured batches
    # --------------------------------------------------------

    logger.info(
        "Measurement: %d batches",
        MEASURE_BATCHES,
    )

    latencies = []

    measured_batches = 0

    measurement_begin = time.perf_counter()

    for _ in range(MEASURE_BATCHES):

        batch_begin = time.perf_counter()

        try:
            x, y = next(iterator)

        except StopIteration:
            break

        elapsed = (
            time.perf_counter() - batch_begin
        )

        latencies.append(elapsed)

        measured_batches += 1

        # Keep the yielded tensors alive until both have
        # been fetched and their shapes checked.
        if (
            x.shape != (BATCH_SIZE, CONTEXT_LENGTH)
            or y.shape != (BATCH_SIZE, CONTEXT_LENGTH)
        ):
            raise RuntimeError(
                "Unexpected batch shape."
            )

    measured_seconds = (
        time.perf_counter() - measurement_begin
    )

    del iterator
    del loader
    del dataset

    gc.collect()

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    if measured_batches == 0:

        raise RuntimeError(
            "No batches were measured."
        )

    effective_target_tokens = (
        measured_batches
        * BATCH_SIZE
        * CONTEXT_LENGTH
    )

    tokens_per_second = (
        effective_target_tokens / measured_seconds
    )

    batches_per_second = (
        measured_batches / measured_seconds
    )

    latency_array = np.asarray(
        latencies,
        dtype=np.float64,
    )

    result = {
        "num_workers": workers,

        "batch_size": BATCH_SIZE,
        "context_length": CONTEXT_LENGTH,

        "pin_memory": PIN_MEMORY,

        "iterator_startup_seconds": round(
            startup_seconds,
            4,
        ),

        "warmup_batches": warmup_count,
        "warmup_seconds": round(
            warmup_seconds,
            4,
        ),

        "measured_batches": measured_batches,
        "measurement_seconds": round(
            measured_seconds,
            4,
        ),

        "target_tokens_processed": (
            effective_target_tokens
        ),

        "batches_per_second": round(
            batches_per_second,
            2,
        ),

        "target_tokens_per_second": round(
            tokens_per_second,
            2,
        ),

        "latency_ms": {
            "mean": round(
                float(np.mean(latency_array)) * 1000,
                4,
            ),

            "median": round(
                float(np.percentile(latency_array, 50)) * 1000,
                4,
            ),

            "p95": round(
                float(np.percentile(latency_array, 95)) * 1000,
                4,
            ),

            "p99": round(
                float(np.percentile(latency_array, 99)) * 1000,
                4,
            ),
        },
    }

    logger.info("-" * 70)

    logger.info(
        "Workers: %d",
        workers,
    )

    logger.info(
        "Measurement time: %.3f seconds",
        measured_seconds,
    )

    logger.info(
        "Batches/s: %.2f",
        batches_per_second,
    )

    logger.info(
        "Target tokens/s: %.0f",
        tokens_per_second,
    )

    logger.info(
        "Mean batch latency: %.3f ms",
        result["latency_ms"]["mean"],
    )

    logger.info(
        "P95 batch latency: %.3f ms",
        result["latency_ms"]["p95"],
    )

    logger.info("-" * 70)

    return result


# ============================================================
# Main
# ============================================================

def main() -> None:

    if not torch.cuda.is_available():

        logger.warning(
            "CUDA is not available. "
            "Benchmarking CPU-side DataLoader."
        )

    else:

        logger.info(
            "GPU: %s",
            torch.cuda.get_device_name(0),
        )

    logger.info(
        "PyTorch: %s",
        torch.__version__,
    )

    logger.info(
        "CPU count: %s",
        __import__("os").cpu_count(),
    )

    logger.info(
        "Batch size: %d",
        BATCH_SIZE,
    )

    logger.info(
        "Workers to test: %s",
        WORKER_CONFIGS,
    )

    manifest, _ = load_metadata()

    results = []

    total_start = time.perf_counter()

    for workers in WORKER_CONFIGS:

        result = benchmark_workers(
            workers=workers,
            manifest=manifest,
        )

        results.append(result)

    total_elapsed = (
        time.perf_counter() - total_start
    )

    # --------------------------------------------------------
    # Rank by throughput
    # --------------------------------------------------------

    ranked = sorted(
        results,
        key=lambda item: item["target_tokens_per_second"],
        reverse=True,
    )

    best = ranked[0]

    report = {
        "configuration": {
            "worker_configs": WORKER_CONFIGS,
            "batch_size": BATCH_SIZE,
            "context_length": CONTEXT_LENGTH,
            "warmup_batches": WARMUP_BATCHES,
            "measurement_batches": MEASURE_BATCHES,
            "pin_memory": PIN_MEMORY,
            "seed": SEED,
        },

        "results": results,

        "ranking": [
            {
                "num_workers": item["num_workers"],
                "target_tokens_per_second": (
                    item["target_tokens_per_second"]
                ),
            }
            for item in ranked
        ],

        "best_num_workers": best["num_workers"],

        "best_target_tokens_per_second": (
            best["target_tokens_per_second"]
        ),

        "total_elapsed_seconds": round(
            total_elapsed,
            3,
        ),
    }

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # Summary table
    # --------------------------------------------------------

    print()
    print("=" * 85)
    print("JAMSHID DATALOADER BENCHMARK RESULTS")
    print("=" * 85)

    print(
        f"{'Workers':>10} "
        f"{'Batches/s':>15} "
        f"{'Tokens/s':>20} "
        f"{'Mean Latency(ms)':>20} "
        f"{'P95 Latency(ms)':>18}"
    )

    print("-" * 85)

    for item in ranked:

        print(
            f"{item['num_workers']:>10} "
            f"{item['batches_per_second']:>15.2f} "
            f"{item['target_tokens_per_second']:>20,.0f} "
            f"{item['latency_ms']['mean']:>20.3f} "
            f"{item['latency_ms']['p95']:>18.3f}"
        )

    print("-" * 85)

    print(
        f"BEST: num_workers={best['num_workers']} | "
        f"{best['target_tokens_per_second']:,.0f} tokens/s"
    )

    print(
        f"Report: {OUTPUT_PATH}"
    )

    print("=" * 85)


if __name__ == "__main__":
    main()
