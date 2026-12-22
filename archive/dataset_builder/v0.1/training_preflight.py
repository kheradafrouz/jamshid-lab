
from __future__ import annotations

import gc
import json
import logging
import math
import random
import sys
import time

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# Paths
# ============================================================

MODEL_ROOT = Path(
    r"E:\PROJECT\JAMSHID\LABORATORY\ARCHITECTURE"
    r"\JAMSHID_12M_V0_0_1"
)

DATA_DIR = Path(
    r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1"
)

REPORT_PATH = DATA_DIR / "training_preflight.json"

if not MODEL_ROOT.exists():
    raise FileNotFoundError(MODEL_ROOT)

sys.path.insert(
    0,
    str(MODEL_ROOT),
)

from jamshid import GPT2Config, GPT2Model

from jamshid_dataloader import (
    JamshidU13Dataset,
    collate_token_windows,
    load_metadata,
)


# ============================================================
# Configuration
# ============================================================

EXPECTED_PARAMETERS = 11_705_856

VOCAB_SIZE = 8192
CONTEXT_LENGTH = 512

EOS_ID = 8191

BATCH_SIZES = [
    1,
    2,
    4,
    8,
    16,
]

PRECISIONS = [
    "fp32",
    "fp16",
    "bf16",
]

WARMUP_STEPS = 2
MEASURE_STEPS = 5

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 1.0

NUM_WORKERS = 0

PIN_MEMORY = True

SEED = 42

SAFE_VRAM_RATIO = 0.85


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger(
    "jamshid.training_preflight"
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Precision helpers
# ============================================================

def make_autocast(precision: str):

    if precision == "fp32":
        return nullcontext()

    if precision == "fp16":
        dtype = torch.float16

    elif precision == "bf16":
        dtype = torch.bfloat16

    else:
        raise ValueError(
            f"Unsupported precision: {precision}"
        )

    return torch.autocast(
        device_type="cuda",
        dtype=dtype,
        enabled=True,
    )


def make_grad_scaler(precision: str):

    enabled = (
        precision == "fp16"
    )

    try:

        return torch.amp.GradScaler(
            "cuda",
            enabled=enabled,
        )

    except (AttributeError, TypeError):

        return torch.cuda.amp.GradScaler(
            enabled=enabled,
        )


# ============================================================
# Device information
# ============================================================

def get_hardware_info() -> dict:

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    properties = torch.cuda.get_device_properties(0)

    capability = torch.cuda.get_device_capability(0)

    return {
        "gpu": properties.name,
        "compute_capability": list(capability),
        "total_vram_bytes": properties.total_memory,
        "total_vram_mib": round(
            properties.total_memory / (1024 ** 2),
            2,
        ),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
    }


# ============================================================
# Dataset construction
# ============================================================

def create_train_loader(
    manifest: dict,
    batch_size: int,
) -> DataLoader:

    info = manifest["splits"]["train"]

    dataset = JamshidU13Dataset(
        path=DATA_DIR / info["file"],
        token_count=info["total_tokens"],
        context_length=CONTEXT_LENGTH,
        stride=CONTEXT_LENGTH,
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=collate_token_windows,
        generator=generator,
    )


# ============================================================
# Model construction
# ============================================================

def create_model(
    device: torch.device,
):

    config = GPT2Config()

    if config.vocab_size != VOCAB_SIZE:

        raise RuntimeError(
            "Model vocabulary does not match tokenizer."
        )

    if config.n_positions != CONTEXT_LENGTH:

        raise RuntimeError(
            "Model context length does not match dataset."
        )

    model = GPT2Model(config)

    parameter_count = model.num_parameters()

    if parameter_count != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"Parameter count mismatch. "
            f"Expected={EXPECTED_PARAMETERS:,}, "
            f"actual={parameter_count:,}"
        )

    # Verify tied embeddings.
    if (
        model.lm_head.weight
        is not model.embeddings.token_embedding.weight
    ):

        raise RuntimeError(
            "Input and output embeddings are not tied."
        )

    model = model.to(device)

    model.train()

    return model, config


# ============================================================
# One complete training step
# ============================================================

def train_step(
    model,
    optimizer,
    scaler,
    x: torch.Tensor,
    y: torch.Tensor,
    precision: str,
    config: GPT2Config,
) -> tuple[float, float]:

    optimizer.zero_grad(
        set_to_none=True
    )

    # X and Y are already shifted by the DataLoader.
    # Do NOT pass labels=y to GPT2Model.forward().
    with make_autocast(precision):

        outputs = model(
            input_ids=x
        )

        logits = outputs["logits"]

        expected_shape = (
            x.size(0),
            x.size(1),
            config.vocab_size,
        )

        if tuple(logits.shape) != expected_shape:

            raise RuntimeError(
                f"Invalid logits shape: {tuple(logits.shape)}"
            )

        # Force the loss computation to FP32 for stability.
        loss = F.cross_entropy(
            logits.float().reshape(
                -1,
                config.vocab_size,
            ),
            y.reshape(-1),
        )

    if not torch.isfinite(loss).item():

        raise FloatingPointError(
            f"Non-finite training loss: {loss.detach().item()}"
        )

    scaler.scale(loss).backward()

    # Gradients must be unscaled before clipping.
    scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=GRADIENT_CLIP,
        error_if_nonfinite=True,
    )

    grad_norm_value = float(
        grad_norm.detach().item()
    )

    if not math.isfinite(grad_norm_value):

        raise FloatingPointError(
            "Non-finite gradient norm."
        )

    scaler.step(optimizer)

    scaler.update()

    loss_value = float(
        loss.detach().item()
    )

    return (
        loss_value,
        grad_norm_value,
    )


# ============================================================
# One benchmark trial
# ============================================================

def run_trial(
    batch_size: int,
    precision: str,
    manifest: dict,
    hardware: dict,
) -> dict:

    logger.info("=" * 75)

    logger.info(
        "TRIAL | precision=%s | batch_size=%d",
        precision.upper(),
        batch_size,
    )

    logger.info("=" * 75)

    result = {
        "precision": precision,
        "batch_size": batch_size,
        "status": "failed",
    }

    model = None
    optimizer = None
    loader = None
    iterator = None
    scaler = None

    measured_losses = []
    measured_grad_norms = []

    device = torch.device("cuda")

    try:

        # ----------------------------------------------------
        # 1. Reproducible model initialization
        # ----------------------------------------------------

        set_seed(SEED)

        model, config = create_model(
            device
        )

        parameter_count = model.num_parameters()

        logger.info(
            "Parameters: %s",
            f"{parameter_count:,}",
        )

        # ----------------------------------------------------
        # 2. Optimizer
        # ----------------------------------------------------

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        scaler = make_grad_scaler(
            precision
        )

        # ----------------------------------------------------
        # 3. DataLoader
        # ----------------------------------------------------

        loader = create_train_loader(
            manifest,
            batch_size,
        )

        iterator = iter(loader)

        # ----------------------------------------------------
        # 4. Initial memory
        # ----------------------------------------------------

        torch.cuda.synchronize()

        free_before, total_memory = (
            torch.cuda.mem_get_info()
        )

        # ----------------------------------------------------
        # 5. Warm-up
        # ----------------------------------------------------

        logger.info(
            "Warm-up: %d steps",
            WARMUP_STEPS,
        )

        warmup_losses = []

        for step in range(WARMUP_STEPS):

            try:

                x, y = next(iterator)

            except StopIteration:

                iterator = iter(loader)

                x, y = next(iterator)

            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            loss_value, grad_norm = train_step(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                x=x,
                y=y,
                precision=precision,
                config=config,
            )

            warmup_losses.append(loss_value)

            logger.info(
                "Warm-up step %d/%d | loss=%.6f | grad_norm=%.5f",
                step + 1,
                WARMUP_STEPS,
                loss_value,
                grad_norm,
            )

            del x, y

        torch.cuda.synchronize()

        # Ignore warm-up allocations and measure steady state.
        torch.cuda.reset_peak_memory_stats()

        # ----------------------------------------------------
        # 6. Measured training steps
        # ----------------------------------------------------

        logger.info(
            "Measurement: %d steps",
            MEASURE_STEPS,
        )

        torch.cuda.synchronize()

        start_time = time.perf_counter()

        for step in range(MEASURE_STEPS):

            try:

                x, y = next(iterator)

            except StopIteration:

                iterator = iter(loader)

                x, y = next(iterator)

            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            loss_value, grad_norm = train_step(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                x=x,
                y=y,
                precision=precision,
                config=config,
            )

            measured_losses.append(
                loss_value
            )

            measured_grad_norms.append(
                grad_norm
            )

            logger.info(
                "Step %d/%d | loss=%.6f | grad_norm=%.5f",
                step + 1,
                MEASURE_STEPS,
                loss_value,
                grad_norm,
            )

            del x, y

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start_time
        )

        # ----------------------------------------------------
        # 7. Memory statistics
        # ----------------------------------------------------

        peak_allocated = (
            torch.cuda.max_memory_allocated()
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved()
        )

        free_after, _ = (
            torch.cuda.mem_get_info()
        )

        # ----------------------------------------------------
        # 8. Throughput
        # ----------------------------------------------------

        target_tokens = (
            MEASURE_STEPS
            * batch_size
            * CONTEXT_LENGTH
        )

        tokens_per_second = (
            target_tokens / elapsed
        )

        result.update({
            "status": "success",

            "parameters": parameter_count,

            "precision": precision,
            "batch_size": batch_size,
            "context_length": CONTEXT_LENGTH,

            "warmup_steps": WARMUP_STEPS,
            "measured_steps": MEASURE_STEPS,

            "measurement_seconds": round(
                elapsed,
                4,
            ),

            "target_tokens_processed": target_tokens,

            "target_tokens_per_second": round(
                tokens_per_second,
                2,
            ),

            "mean_step_seconds": round(
                elapsed / MEASURE_STEPS,
                5,
            ),

            "warmup_losses": warmup_losses,

            "measured_losses": measured_losses,

            "mean_measured_loss": round(
                float(np.mean(measured_losses)),
                6,
            ),

            "maximum_gradient_norm": round(
                max(measured_grad_norms),
                6,
            ),

            "peak_memory": {
                "allocated_bytes": peak_allocated,
                "allocated_mib": round(
                    peak_allocated / (1024 ** 2),
                    2,
                ),

                "reserved_bytes": peak_reserved,
                "reserved_mib": round(
                    peak_reserved / (1024 ** 2),
                    2,
                ),

                "free_before_bytes": free_before,
                "free_after_bytes": free_after,

                "total_vram_bytes": total_memory,

                "reserved_vram_ratio": round(
                    peak_reserved / total_memory,
                    4,
                ),
            },

            "grad_scaler_enabled": scaler.is_enabled(),

            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
        })

        result["safe_vram"] = (
            peak_reserved
            <= hardware["total_vram_bytes"] * SAFE_VRAM_RATIO
        )

        logger.info("-" * 75)

        logger.info(
            "SUCCESS | %s | batch=%d",
            precision.upper(),
            batch_size,
        )

        logger.info(
            "Tokens/s: %.0f",
            tokens_per_second,
        )

        logger.info(
            "Peak allocated: %.2f MiB",
            peak_allocated / (1024 ** 2),
        )

        logger.info(
            "Peak reserved: %.2f MiB",
            peak_reserved / (1024 ** 2),
        )

        logger.info(
            "Loss: %.6f",
            result["mean_measured_loss"],
        )

        logger.info("-" * 75)

    except torch.cuda.OutOfMemoryError as exc:

        logger.warning(
            "CUDA OOM | precision=%s | batch=%d",
            precision,
            batch_size,
        )

        result.update({
            "status": "out_of_memory",
            "error": str(exc).splitlines()[0],
        })

    finally:

        iterator = None
        loader = None
        optimizer = None
        scaler = None
        model = None

        gc.collect()

        torch.cuda.empty_cache()

    return result


# ============================================================
# Recommendation
# ============================================================

def make_recommendations(
    results: list[dict],
    total_vram_bytes: int,
) -> dict:

    recommendations = {}

    for precision in PRECISIONS:

        candidates = [
            result
            for result in results
            if (
                result["precision"] == precision
                and result["status"] == "success"
            )
        ]

        if not candidates:
            continue

        safe_candidates = [
            result
            for result in candidates
            if result.get("safe_vram", False)
        ]

        selected_pool = (
            safe_candidates
            if safe_candidates
            else candidates
        )

        best = max(
            selected_pool,
            key=lambda item: item[
                "target_tokens_per_second"
            ],
        )

        recommendations[precision] = {
            "batch_size": best["batch_size"],

            "tokens_per_second": (
                best["target_tokens_per_second"]
            ),

            "peak_allocated_mib": (
                best["peak_memory"]["allocated_mib"]
            ),

            "peak_reserved_mib": (
                best["peak_memory"]["reserved_mib"]
            ),

            "safe_vram": best.get(
                "safe_vram",
                False,
            ),
        }

    all_candidates = [
        result
        for result in results
        if (
            result["status"] == "success"
            and result.get("safe_vram", False)
        )
    ]

    overall = None

    if all_candidates:

        best = max(
            all_candidates,
            key=lambda item: item[
                "target_tokens_per_second"
            ],
        )

        overall = {
            "precision": best["precision"],
            "batch_size": best["batch_size"],
            "tokens_per_second": (
                best["target_tokens_per_second"]
            ),
            "peak_allocated_mib": (
                best["peak_memory"]["allocated_mib"]
            ),
            "peak_reserved_mib": (
                best["peak_memory"]["reserved_mib"]
            ),
        }

    return {
        "safe_vram_ratio_limit": SAFE_VRAM_RATIO,
        "per_precision": recommendations,
        "overall_candidate": overall,
    }


# ============================================================
# Main
# ============================================================

def main() -> None:

    logger.info("=" * 75)
    logger.info("JAMSHID 12M GPU TRAINING PREFLIGHT")
    logger.info("=" * 75)

    # --------------------------------------------------------
    # 1. Environment
    # --------------------------------------------------------

    hardware = get_hardware_info()

    logger.info(
        "GPU: %s",
        hardware["gpu"],
    )

    logger.info(
        "Compute capability: %s",
        hardware["compute_capability"],
    )

    logger.info(
        "VRAM: %.2f MiB",
        hardware["total_vram_mib"],
    )

    logger.info(
        "BF16 supported: %s",
        hardware["bf16_supported"],
    )

    logger.info(
        "PyTorch: %s",
        hardware["pytorch_version"],
    )

    logger.info(
        "CUDA: %s",
        hardware["cuda_version"],
    )

    # --------------------------------------------------------
    # 2. Model configuration
    # --------------------------------------------------------

    config = GPT2Config()

    logger.info("-" * 75)
    logger.info("MODEL CONFIGURATION")
    logger.info("-" * 75)

    logger.info(
        "Vocabulary: %d",
        config.vocab_size,
    )

    logger.info(
        "Positions: %d",
        config.n_positions,
    )

    logger.info(
        "Embedding dimension: %d",
        config.n_embd,
    )

    logger.info(
        "Layers: %d",
        config.n_layer,
    )

    logger.info(
        "Heads: %d",
        config.n_head,
    )

    logger.info(
        "Dropout: %.3f",
        config.dropout,
    )

    # --------------------------------------------------------
    # 3. Dataset validation
    # --------------------------------------------------------

    manifest, _ = load_metadata()

    train_tokens = manifest[
        "splits"
    ]["train"]["total_tokens"]

    logger.info(
        "Train tokens: %s",
        f"{train_tokens:,}",
    )

    # --------------------------------------------------------
    # 4. Precision support
    # --------------------------------------------------------

    precision_list = [
        "fp32",
        "fp16",
    ]

    if hardware["bf16_supported"]:

        precision_list.append(
            "bf16"
        )

    else:

        logger.warning(
            "BF16 is not supported by this GPU. Skipping BF16."
        )

    # --------------------------------------------------------
    # 5. Run trials
    # --------------------------------------------------------

    results = []

    for precision in precision_list:

        oom_seen = False

        for batch_size in BATCH_SIZES:

            if oom_seen:

                results.append({
                    "precision": precision,
                    "batch_size": batch_size,
                    "status": "skipped_after_oom",
                })

                continue

            result = run_trial(
                batch_size=batch_size,
                precision=precision,
                manifest=manifest,
                hardware=hardware,
            )

            results.append(result)

            if result["status"] == "out_of_memory":

                oom_seen = True

                logger.warning(
                    "Skipping larger batch sizes for %s "
                    "after the first OOM.",
                    precision.upper(),
                )

    # --------------------------------------------------------
    # 6. Recommendations
    # --------------------------------------------------------

    recommendations = make_recommendations(
        results,
        hardware["total_vram_bytes"],
    )

    # --------------------------------------------------------
    # 7. Report
    # --------------------------------------------------------

    report = {
        "version": 1,

        "model": {
            "name": "Jamshid 12M v0.0.1",

            "parameters": EXPECTED_PARAMETERS,

            "architecture": {
                "type": "GPT2-style decoder-only Transformer",
                "layers": config.n_layer,
                "heads": config.n_head,
                "embedding_dim": config.n_embd,
                "context_length": config.n_positions,
                "vocab_size": config.vocab_size,
                "dropout": config.dropout,
                "tied_embeddings": True,
            },
        },

        "hardware": hardware,

        "dataset": {
            "format": "jamshid-u13-bitpacked-v1",
            "train_tokens": train_tokens,
        },

        "configuration": {
            "batch_sizes": BATCH_SIZES,
            "precisions": precision_list,

            "warmup_steps": WARMUP_STEPS,
            "measure_steps": MEASURE_STEPS,

            "num_workers": NUM_WORKERS,
            "pin_memory": PIN_MEMORY,

            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,

            "seed": SEED,
        },

        "important_loss_semantics": (
            "DataLoader already returns shifted X and Y. "
            "The model is called without labels. "
            "Cross entropy is calculated directly between "
            "logits and Y to avoid a second shift."
        ),

        "results": results,

        "recommendations": recommendations,
    }

    with REPORT_PATH.open(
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
    # 8. Print table
    # --------------------------------------------------------

    print()

    print("=" * 105)
    print("JAMSHID 12M GPU PREFLIGHT RESULTS")
    print("=" * 105)

    print(
        f"{'Precision':<12}"
        f"{'Batch':>8}"
        f"{'Tokens/s':>18}"
        f"{'Allocated MiB':>18}"
        f"{'Reserved MiB':>17}"
        f"{'Status':>18}"
    )

    print("-" * 105)

    for result in results:

        if result["status"] == "success":

            memory = result["peak_memory"]

            print(
                f"{result['precision']:<12}"
                f"{result['batch_size']:>8}"
                f"{result['target_tokens_per_second']:>18,.0f}"
                f"{memory['allocated_mib']:>18.1f}"
                f"{memory['reserved_mib']:>17.1f}"
                f"{'PASS':>18}"
            )

        else:

            print(
                f"{result['precision']:<12}"
                f"{result['batch_size']:>8}"
                f"{'-':>18}"
                f"{'-':>18}"
                f"{'-':>17}"
                f"{result['status']:>18}"
            )

    print("-" * 105)

    overall = recommendations["overall_candidate"]

    if overall is not None:

        print(
            "Best safe candidate: "
            f"{overall['precision'].upper()} | "
            f"Batch={overall['batch_size']} | "
            f"{overall['tokens_per_second']:,.0f} tokens/s"
        )

    else:

        print(
            "No candidate met the VRAM safety threshold."
        )

    print(
        f"Report: {REPORT_PATH}"
    )

    print("=" * 105)


if __name__ == "__main__":
    main()
