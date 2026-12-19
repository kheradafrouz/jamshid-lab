from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import random
import sys
import time

from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Sampler


# ============================================================
# Paths
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent

VERSION_ROOT = SCRIPT_DIR.parent
TRAINING_ROOT = VERSION_ROOT.parent
LABORATORY_ROOT = TRAINING_ROOT.parent

MODEL_ROOT = (
    LABORATORY_ROOT
    / "architecture"
    / "jamshid_12m_v0_0_1"
)

DATASET_BUILDER_ROOT = (
    LABORATORY_ROOT
    / "dataset_builder"
)

DATASET_BUILDER_VERSION_ROOT = (
    DATASET_BUILDER_ROOT
    / "v0.1"
)

DATA_DIR = Path(
    r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1"
)

# IMPORTANT:
# Keep pilot_001 untouched.
# This is a new independent experiment.
RUN_DIR = (
    VERSION_ROOT
    / "runs"
    / "jamshid_12m_v0_0_1"
    / "experiment_001"
)

LATEST_CHECKPOINT = RUN_DIR / "latest.pt"
BEST_CHECKPOINT = RUN_DIR / "best.pt"

METRICS_PATH = RUN_DIR / "metrics.jsonl"
LOG_PATH = RUN_DIR / "training.log"
SUMMARY_PATH = RUN_DIR / "summary.json"


# ============================================================
# Module paths and imports
# ============================================================

if not MODEL_ROOT.is_dir():
    raise FileNotFoundError(
        f"Model directory not found: {MODEL_ROOT}"
    )

if not DATASET_BUILDER_ROOT.is_dir():
    raise FileNotFoundError(
        f"Dataset builder directory not found: "
        f"{DATASET_BUILDER_ROOT}"
    )

if not DATASET_BUILDER_VERSION_ROOT.is_dir():
    raise FileNotFoundError(
        f"Dataset builder version directory not found: "
        f"{DATASET_BUILDER_VERSION_ROOT}"
    )

if not DATA_DIR.is_dir():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATA_DIR}"
    )

MODEL_MODULE_PATH = (
    MODEL_ROOT
    / "jamshid"
    / "model.py"
)

DATALOADER_MODULE_PATH = (
    DATASET_BUILDER_VERSION_ROOT
    / "jamshid_dataloader.py"
)

if not MODEL_MODULE_PATH.is_file():
    raise FileNotFoundError(
        f"Model module not found: {MODEL_MODULE_PATH}"
    )

if not DATALOADER_MODULE_PATH.is_file():
    raise FileNotFoundError(
        f"DataLoader module not found: {DATALOADER_MODULE_PATH}"
    )

sys.path.insert(
    0,
    str(DATASET_BUILDER_VERSION_ROOT.resolve()),
)

sys.path.insert(
    0,
    str(MODEL_ROOT.resolve()),
)

from jamshid import GPT2Config, GPT2Model

from jamshid_dataloader import (
    JamshidU13Dataset,
    collate_token_windows,
    load_metadata,
)


# ============================================================
# Experiment configuration
# ============================================================

RUN_NAME = "jamshid_12m_v0_0_1_experiment_001"

SEED = 42

MAX_STEPS = 1000

BATCH_SIZE = 8
CONTEXT_LENGTH = 512

PRECISION = "fp16"

NUM_WORKERS = 0
PIN_MEMORY = True

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01

WARMUP_STEPS = 100

MAX_GRAD_NORM = 1.0

EVAL_INTERVAL = 200

# Number of validation batches.
# Set to None to evaluate the entire validation split.
EVAL_BATCHES = 64

CHECKPOINT_INTERVAL = 100

LOG_INTERVAL = 50

VOCAB_SIZE = 8192
EXPECTED_PARAMETERS = 11_705_856

# No learning-rate decay in this experiment.
# LR warms up and then stays constant.

RESUME = True

CHECKPOINT_VERSION = 2


# ============================================================
# Logging
# ============================================================

def setup_logging() -> logging.Logger:

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = logging.getLogger(
        "jamshid.training"
    )

    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        LOG_PATH,
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = setup_logging()


# ============================================================
# File and JSON utilities
# ============================================================

def write_json_atomic(
    path: Path,
    data: dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.flush()
        os.fsync(file.fileno())

    os.replace(
        temporary,
        path,
    )


def append_jsonl(
    path: Path,
    record: dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
            ) + "\n"
        )

        file.flush()
        os.fsync(file.fileno())


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(
                4 * 1024 * 1024
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def hash_dataset_file(
    relative_path: str,
) -> dict:

    path = (DATA_DIR / relative_path).resolve()

    # Do not allow manifest paths to escape DATA_DIR.
    try:
        path.relative_to(DATA_DIR.resolve())

    except ValueError as exc:
        raise RuntimeError(
            f"Dataset path escapes DATA_DIR: {relative_path}"
        ) from exc

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset split file not found: {path}"
        )

    logger.info(
        "Hashing dataset file: %s",
        path.name,
    )

    return {
        "file": str(path),

        "size_bytes": path.stat().st_size,

        "sha256": sha256_file(path),
    }


def set_seed(
    seed: int,
) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


# ============================================================
# Runtime and code fingerprints
# ============================================================

def get_code_fingerprints() -> dict:

    return {
        "training_script": sha256_file(SCRIPT_PATH),

        "model_module": sha256_file(
            MODEL_MODULE_PATH
        ),

        "dataloader_module": sha256_file(
            DATALOADER_MODULE_PATH
        ),
    }


def get_runtime_fingerprint(
    hardware: dict,
) -> dict:

    return {
        "python": sys.version,

        "pytorch": torch.__version__,

        "cuda": torch.version.cuda,

        "gpu": hardware["gpu"],

        "compute_capability": hardware[
            "compute_capability"
        ],

        "tf32_matmul": (
            torch.backends.cuda.matmul.allow_tf32
        ),

        "cudnn_tf32": (
            torch.backends.cudnn.allow_tf32
        ),
    }


def get_run_config(
    model_config: GPT2Config,
    dataset_manifest_hash: str,
    dataset_files: dict,
    hardware: dict,
) -> dict:

    return {
        "run_name": RUN_NAME,

        "model": asdict(model_config),

        "expected_parameters": EXPECTED_PARAMETERS,

        "dataset_dir": str(DATA_DIR.resolve()),

        "dataset_manifest_sha256": dataset_manifest_hash,

        "dataset_files": dataset_files,

        "code_fingerprints": get_code_fingerprints(),

        "runtime": get_runtime_fingerprint(hardware),

        "precision": PRECISION,

        "batch_size": BATCH_SIZE,

        "context_length": CONTEXT_LENGTH,

        "num_workers": NUM_WORKERS,

        "pin_memory": PIN_MEMORY,

        "max_steps": MAX_STEPS,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "warmup_steps": WARMUP_STEPS,

        "max_grad_norm": MAX_GRAD_NORM,

        "eval_interval": EVAL_INTERVAL,

        "eval_batches": EVAL_BATCHES,

        "checkpoint_interval": CHECKPOINT_INTERVAL,

        "log_interval": LOG_INTERVAL,

        "seed": SEED,

        "optimizer": "AdamW",

        "loss": "CrossEntropyLoss",

        "loss_semantics": (
            "DataLoader returns shifted X and Y. "
            "Model receives X only. "
            "Cross entropy compares logits directly with Y."
        ),
    }


# ============================================================
# Hardware validation
# ============================================================

def inspect_hardware() -> dict:

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. "
            "This experiment requires a CUDA GPU."
        )

    properties = (
        torch.cuda.get_device_properties(0)
    )

    capability = (
        torch.cuda.get_device_capability(0)
    )

    bf16_supported = (
        torch.cuda.is_bf16_supported()
    )

    hardware = {
        "gpu": properties.name,

        "compute_capability": list(capability),

        "total_vram_bytes": properties.total_memory,

        "total_vram_mib": round(
            properties.total_memory / (1024 ** 2),
            2,
        ),

        "cuda": torch.version.cuda,

        "pytorch": torch.__version__,

        "bf16_supported": bf16_supported,
    }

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
        "PyTorch: %s",
        hardware["pytorch"],
    )

    logger.info(
        "CUDA: %s",
        hardware["cuda"],
    )

    logger.info(
        "BF16 supported: %s",
        bf16_supported,
    )

    return hardware


# ============================================================
# Resumable random sampler
# ============================================================

class ResumableRandomSampler(Sampler[int]):
    """
    Deterministic random permutation with resumable offset.

    Each epoch has a deterministic but different permutation.

    On resume, the sampler recreates the same permutation
    and skips the already-consumed indices.
    """

    def __init__(
        self,
        data_source,
        seed: int,
        start_index: int = 0,
    ):

        self.data_source = data_source

        self.seed = int(seed)

        self.start_index = int(start_index)

        if not (
            0 <= self.start_index <= len(data_source)
        ):
            raise ValueError(
                f"Invalid sampler offset: {self.start_index}"
            )

    def __iter__(self) -> Iterator[int]:

        generator = torch.Generator()

        generator.manual_seed(
            self.seed
        )

        indices = torch.randperm(
            len(self.data_source),
            generator=generator,
        )

        selected = indices[
            self.start_index:
        ]

        yield from selected.tolist()

    def __len__(self) -> int:

        return (
            len(self.data_source)
            - self.start_index
        )


# ============================================================
# DataLoader construction
# ============================================================

def create_train_loader(
    manifest: dict,
    epoch: int,
    sampler_offset: int,
) -> DataLoader:

    info = manifest["splits"]["train"]

    dataset = JamshidU13Dataset(
        path=DATA_DIR / info["file"],

        token_count=info["total_tokens"],

        context_length=CONTEXT_LENGTH,

        stride=CONTEXT_LENGTH,
    )

    expected_blocks = int(
        info["non_overlapping_blocks"]
    )

    if len(dataset) != expected_blocks:
        raise RuntimeError(
            "Train dataset block count mismatch. "
            f"Expected={expected_blocks}, "
            f"actual={len(dataset)}"
        )

    if not 0 <= sampler_offset <= len(dataset):
        raise RuntimeError(
            "Checkpoint sampler offset is outside "
            "the current train dataset."
        )

    sampler = ResumableRandomSampler(
        dataset,
        seed=SEED + epoch,
        start_index=sampler_offset,
    )

    loader_generator = torch.Generator()

    loader_generator.manual_seed(
        SEED + epoch + 100_000
    )

    return DataLoader(
        dataset,

        batch_size=BATCH_SIZE,

        sampler=sampler,

        shuffle=False,

        drop_last=True,

        num_workers=NUM_WORKERS,

        pin_memory=PIN_MEMORY,

        collate_fn=collate_token_windows,

        generator=loader_generator,
    )


def create_validation_loader(
    manifest: dict,
) -> DataLoader:

    info = manifest["splits"]["validation"]

    dataset = JamshidU13Dataset(
        path=DATA_DIR / info["file"],

        token_count=info["total_tokens"],

        context_length=CONTEXT_LENGTH,

        stride=CONTEXT_LENGTH,
    )

    sampler = ResumableRandomSampler(
        dataset,
        seed=SEED + 99_999,
        start_index=0,
    )

    generator = torch.Generator()

    generator.manual_seed(
        SEED + 199_999
    )

    return DataLoader(
        dataset,

        batch_size=BATCH_SIZE,

        sampler=sampler,

        shuffle=False,

        drop_last=False,

        num_workers=0,

        pin_memory=PIN_MEMORY,

        collate_fn=collate_token_windows,

        generator=generator,
    )


# ============================================================
# Model initialization
# ============================================================

def create_model(
    device: torch.device,
) -> tuple[GPT2Model, GPT2Config]:

    config = GPT2Config()

    if config.vocab_size != VOCAB_SIZE:
        raise RuntimeError(
            "Model vocabulary does not match the dataset."
        )

    if config.n_positions != CONTEXT_LENGTH:
        raise RuntimeError(
            "Model context length does not match the dataset."
        )

    model = GPT2Model(config)

    parameters = model.num_parameters()

    if parameters != EXPECTED_PARAMETERS:
        raise RuntimeError(
            f"Unexpected parameter count. "
            f"Expected={EXPECTED_PARAMETERS:,}, "
            f"actual={parameters:,}"
        )

    if (
        model.lm_head.weight
        is not model.embeddings.token_embedding.weight
    ):
        raise RuntimeError(
            "Weight tying is not active."
        )

    model = model.to(device)

    logger.info("Model initialized.")

    logger.info(
        "Parameters: %s",
        f"{parameters:,}",
    )

    logger.info(
        "Architecture: %d layers | %d heads | "
        "embedding=%d | context=%d",
        config.n_layer,
        config.n_head,
        config.n_embd,
        config.n_positions,
    )

    return model, config


# ============================================================
# Mixed precision
# ============================================================

def create_grad_scaler():

    if PRECISION != "fp16":
        raise ValueError(
            "This experiment is configured for FP16."
        )

    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=True,
        )

    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(
            enabled=True,
        )


def autocast_context():

    return torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(PRECISION == "fp16"),
    )


# ============================================================
# Learning rate warmup
# ============================================================

def get_learning_rate(
    optimizer_steps: int,
) -> float:

    if WARMUP_STEPS <= 0:
        return LEARNING_RATE

    factor = min(
        (optimizer_steps + 1) / WARMUP_STEPS,
        1.0,
    )

    return LEARNING_RATE * factor


def update_learning_rate(
    optimizer,
    optimizer_steps: int,
) -> float:

    learning_rate = get_learning_rate(
        optimizer_steps
    )

    for group in optimizer.param_groups:
        group["lr"] = learning_rate

    return learning_rate


# ============================================================
# Training step
# ============================================================

def train_step(
    model: GPT2Model,
    optimizer,
    scaler,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> dict:

    optimizer.zero_grad(
        set_to_none=True
    )

    x = x.to(
        device,
        non_blocking=True,
    )

    y = y.to(
        device,
        non_blocking=True,
    )

    if x.ndim != 2 or y.ndim != 2:
        raise RuntimeError(
            "Input and target tensors must be 2D."
        )

    if x.shape != y.shape:
        raise RuntimeError(
            f"Input/target shape mismatch: "
            f"{tuple(x.shape)} vs {tuple(y.shape)}"
        )

    with autocast_context():

        outputs = model(
            input_ids=x
        )

        logits = outputs["logits"]

        expected_shape = (
            x.shape[0],
            x.shape[1],
            VOCAB_SIZE,
        )

        if tuple(logits.shape) != expected_shape:
            raise RuntimeError(
                f"Invalid logits shape: {tuple(logits.shape)}. "
                f"Expected={expected_shape}"
            )

        # Keep Cross Entropy in FP32.
        loss = F.cross_entropy(
            logits.float().reshape(
                -1,
                VOCAB_SIZE,
            ),

            y.reshape(-1),
        )

    loss_value = float(
        loss.detach().item()
    )

    if not math.isfinite(loss_value):
        raise FloatingPointError(
            f"Non-finite training loss: {loss_value}"
        )

    scaler.scale(loss).backward()

    scaler.unscale_(optimizer)

    grad_norm_tensor = (
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
            error_if_nonfinite=False,
        )
    )

    grad_norm = float(
        grad_norm_tensor.detach().item()
    )

    old_scale = scaler.get_scale()

    if not math.isfinite(grad_norm):

        if not scaler.is_enabled():
            raise FloatingPointError(
                "Non-finite gradient norm without GradScaler."
            )

        # GradScaler should detect Inf/NaN during unscale.
        # scaler.step() will skip the optimizer update.
        scaler.step(optimizer)

        scaler.update()

        new_scale = scaler.get_scale()

        if new_scale >= old_scale:
            raise FloatingPointError(
                "GradScaler did not reduce its scale "
                "after detecting non-finite gradients."
            )

        return {
            "loss": loss_value,

            "grad_norm": None,

            "optimizer_skipped": True,

            "scale": new_scale,
        }

    scaler.step(optimizer)

    scaler.update()

    new_scale = scaler.get_scale()

    skipped = (
        scaler.is_enabled()
        and new_scale < old_scale
    )

    return {
        "loss": loss_value,

        "grad_norm": grad_norm,

        "optimizer_skipped": skipped,

        "scale": new_scale,
    }


# ============================================================
# Validation
# ============================================================

@torch.inference_mode()
def evaluate(
    model: GPT2Model,
    loader: DataLoader,
    device: torch.device,
) -> dict:

    was_training = model.training

    model.eval()

    total_loss = 0.0
    total_tokens = 0
    evaluated_batches = 0

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    try:
        iterator = iter(loader)

        while (
            EVAL_BATCHES is None
            or evaluated_batches < EVAL_BATCHES
        ):
            try:
                x, y = next(iterator)
            except StopIteration:
                break

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with autocast_context():
                logits = model(input_ids=x)["logits"]

                expected_shape = (
                    x.shape[0],
                    x.shape[1],
                    VOCAB_SIZE,
                )

                if tuple(logits.shape) != expected_shape:
                    raise RuntimeError(
                        f"Invalid validation logits shape: "
                        f"{tuple(logits.shape)}. "
                        f"Expected={expected_shape}"
                    )

                loss_sum = F.cross_entropy(
                    logits.float().reshape(-1, VOCAB_SIZE),
                    y.reshape(-1),
                    reduction="sum",
                )

            if not torch.isfinite(loss_sum).item():
                raise FloatingPointError(
                    "Non-finite validation loss."
                )

            total_loss += float(loss_sum.item())
            total_tokens += y.numel()
            evaluated_batches += 1

    finally:
        torch.cuda.synchronize()
        model.train(was_training)

    elapsed = time.perf_counter() - start_time

    if total_tokens == 0:
        raise RuntimeError(
            "Validation produced zero tokens."
        )

    mean_loss = total_loss / total_tokens

    perplexity = (
        math.exp(mean_loss)
        if mean_loss < 50
        else None
    )

    return {
        "batches": evaluated_batches,
        "tokens": total_tokens,
        "loss": mean_loss,
        "perplexity": perplexity,
        "elapsed_seconds": elapsed,
        "tokens_per_second": (
            total_tokens / max(elapsed, 1e-9)
        ),
    }

# ============================================================
# RNG state
# ============================================================

def capture_rng_state() -> dict:

    return {
        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch_cpu": torch.get_rng_state(),

        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(
    state: dict,
) -> None:

    random.setstate(
        state["python"]
    )

    np.random.set_state(
        state["numpy"]
    )

    torch.set_rng_state(
        state["torch_cpu"]
    )

    torch.cuda.set_rng_state_all(
        state["torch_cuda"]
    )


# ============================================================
# Checkpointing
# ============================================================

def make_checkpoint(
    model,
    optimizer,
    scaler,
    run_config: dict,
    global_step: int,
    optimizer_steps: int,
    epoch: int,
    sampler_offset: int,
    best_val_loss: float,
    skipped_updates: int,
    completed: bool,
    runtime_state: dict,
) -> dict:

    return {
        "version": CHECKPOINT_VERSION,

        "run_name": RUN_NAME,

        "run_config": run_config,

        "global_step": global_step,

        "optimizer_steps": optimizer_steps,

        "epoch": epoch,

        "sampler_offset": sampler_offset,

        "best_val_loss": best_val_loss,

        "skipped_updates": skipped_updates,

        "completed": completed,

        "runtime_state": runtime_state,

        "model": model.state_dict(),

        "optimizer": optimizer.state_dict(),

        "scaler": scaler.state_dict(),

        "rng": capture_rng_state(),
    }


def atomic_torch_save(
    checkpoint: dict,
    path: Path,
) -> None:

    temporary = path.with_name(
        path.name + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary,
    )

    # Atomic replacement on the same filesystem.
    os.replace(
        temporary,
        path,
    )


def save_checkpoint(
    model,
    optimizer,
    scaler,
    run_config: dict,
    global_step: int,
    optimizer_steps: int,
    epoch: int,
    sampler_offset: int,
    best_val_loss: float,
    skipped_updates: int,
    completed: bool,
    is_best: bool,
    runtime_state: dict,
) -> None:

    checkpoint = make_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        run_config=run_config,
        global_step=global_step,
        optimizer_steps=optimizer_steps,
        epoch=epoch,
        sampler_offset=sampler_offset,
        best_val_loss=best_val_loss,
        skipped_updates=skipped_updates,
        completed=completed,
        runtime_state=runtime_state,
    )

    atomic_torch_save(
        checkpoint,
        LATEST_CHECKPOINT,
    )

    if is_best:
        atomic_torch_save(
            checkpoint,
            BEST_CHECKPOINT,
        )

    logger.info(
        "Checkpoint saved | step=%d | best=%s | completed=%s",
        global_step,
        is_best,
        completed,
    )


def load_checkpoint(
    model,
    optimizer,
    scaler,
    run_config: dict,
) -> dict | None:

    if not RESUME:
        return None

    if not LATEST_CHECKPOINT.exists():
        return None

    logger.info(
        "Loading checkpoint: %s",
        LATEST_CHECKPOINT,
    )

    try:
        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location="cpu",
        )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Invalid checkpoint format."
        )

    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            "Unsupported checkpoint version. "
            f"Expected={CHECKPOINT_VERSION}, "
            f"actual={checkpoint.get('version')}"
        )

    if checkpoint.get("run_name") != RUN_NAME:
        raise RuntimeError(
            "Checkpoint run name mismatch."
        )

    if checkpoint.get("run_config") != run_config:
        raise RuntimeError(
            "Checkpoint configuration mismatch. "
            "Refusing to resume with different settings, "
            "code, environment, or dataset files."
        )

    required_fields = {
        "global_step",
        "optimizer_steps",
        "epoch",
        "sampler_offset",
        "best_val_loss",
        "skipped_updates",
        "model",
        "optimizer",
        "scaler",
        "rng",
        "runtime_state",
    }

    missing_fields = (
        required_fields - checkpoint.keys()
    )

    if missing_fields:
        raise RuntimeError(
            f"Checkpoint is missing fields: {missing_fields}"
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scaler.load_state_dict(
        checkpoint["scaler"]
    )

    restore_rng_state(
        checkpoint["rng"]
    )

    logger.info(
        "Checkpoint restored."
    )

    logger.info(
        "Resuming global step: %d",
        checkpoint["global_step"],
    )

    return checkpoint


# ============================================================
# Metrics consistency
# ============================================================

def reconcile_metrics(
    checkpoint: dict | None,
) -> None:
    """
    Remove metric records that are ahead of the latest checkpoint.

    If a crash happens after writing metrics but before saving
    the checkpoint, those records must not survive a resume.
    Otherwise the same steps may be logged twice.
    """

    if not METRICS_PATH.exists():
        return

    if checkpoint is None:
        raise RuntimeError(
            "Metrics file exists but no checkpoint was found. "
            "Refusing to overwrite potentially useful run data."
        )

    checkpoint_step = int(
        checkpoint["global_step"]
    )

    kept_lines = []

    with METRICS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid Metrics JSON at line {line_number}."
                ) from exc

            metric_step = record.get("global_step")

            if metric_step is None:
                raise RuntimeError(
                    f"Metric at line {line_number} "
                    "does not contain global_step."
                )

            if int(metric_step) <= checkpoint_step:
                kept_lines.append(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

    temporary = METRICS_PATH.with_name(
        METRICS_PATH.name + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.writelines(kept_lines)

        file.flush()
        os.fsync(file.fileno())

    os.replace(
        temporary,
        METRICS_PATH,
    )

    logger.info(
        "Metrics reconciled | checkpoint_step=%d | kept_records=%d",
        checkpoint_step,
        len(kept_lines),
    )


def log_metric(
    record: dict,
) -> None:

    record["run_name"] = RUN_NAME

    append_jsonl(
        METRICS_PATH,
        record,
    )


# ============================================================
# Runtime state and summary
# ============================================================

def get_runtime_state(
    hardware: dict,
    process_start: float,
    elapsed_before_resume: float,
    last_validation_loss: float | None,
    previous_peak_allocated: int = 0,
    previous_peak_reserved: int = 0,
) -> dict:

    process_elapsed = (
        time.perf_counter() - process_start
    )

    total_elapsed = (
        elapsed_before_resume + process_elapsed
    )

    return {
        "hardware": hardware,

        "elapsed_seconds": total_elapsed,

        "last_validation_loss": last_validation_loss,

        "peak_allocated_bytes": max(
            previous_peak_allocated,
            torch.cuda.max_memory_allocated(),
        ),

        "peak_reserved_bytes": max(
            previous_peak_reserved,
            torch.cuda.max_memory_reserved(),
        ),
    }


def build_summary(
    model_parameters: int,
    model_config: GPT2Config,
    hardware: dict,
    global_step: int,
    optimizer_steps: int,
    skipped_updates: int,
    best_val_loss: float,
    last_validation_loss: float | None,
    elapsed_seconds: float,
    peak_allocated_bytes: int,
    peak_reserved_bytes: int,
) -> dict:

    return {
        "version": 2,

        "run_name": RUN_NAME,

        "model": {
            "name": "Jamshid 12M v0.0.1",

            "parameters": model_parameters,

            "configuration": asdict(model_config),
        },

        "hardware": hardware,

        "training": {
            "completed": (
                global_step >= MAX_STEPS
            ),

            "global_steps": global_step,

            "successful_optimizer_steps": optimizer_steps,

            "skipped_updates": skipped_updates,

            "batch_size": BATCH_SIZE,

            "context_length": CONTEXT_LENGTH,

            "precision": PRECISION,

            "optimizer": "AdamW",

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "warmup_steps": WARMUP_STEPS,

            "best_validation_loss": best_val_loss,

            "last_validation_loss": last_validation_loss,

            "elapsed_seconds": round(
                elapsed_seconds,
                2,
            ),
        },

        "memory": {
            "peak_allocated_bytes": peak_allocated_bytes,

            "peak_allocated_mib": round(
                peak_allocated_bytes / (1024 ** 2),
                2,
            ),

            "peak_reserved_bytes": peak_reserved_bytes,

            "peak_reserved_mib": round(
                peak_reserved_bytes / (1024 ** 2),
                2,
            ),
        },

        "checkpoints": {
            "latest": str(LATEST_CHECKPOINT),

            "best": str(BEST_CHECKPOINT),
        },

        "metrics_file": str(METRICS_PATH),
    }


def recover_summary_from_checkpoint(
    checkpoint: dict,
    model: GPT2Model,
    model_config: GPT2Config,
    fallback_hardware: dict,
) -> None:

    runtime_state = checkpoint["runtime_state"]

    hardware = runtime_state.get(
        "hardware",
        fallback_hardware,
    )

    summary = build_summary(
        model_parameters=model.num_parameters(),

        model_config=model_config,

        hardware=hardware,

        global_step=int(
            checkpoint["global_step"]
        ),

        optimizer_steps=int(
            checkpoint["optimizer_steps"]
        ),

        skipped_updates=int(
            checkpoint["skipped_updates"]
        ),

        best_val_loss=float(
            checkpoint["best_val_loss"]
        ),

        last_validation_loss=runtime_state.get(
            "last_validation_loss"
        ),

        elapsed_seconds=float(
            runtime_state.get("elapsed_seconds", 0.0)
        ),

        peak_allocated_bytes=int(
            runtime_state.get("peak_allocated_bytes", 0)
        ),

        peak_reserved_bytes=int(
            runtime_state.get("peak_reserved_bytes", 0)
        ),
    )

    write_json_atomic(
        SUMMARY_PATH,
        summary,
    )

    logger.info(
        "Recovered missing summary from completed checkpoint."
    )


# ============================================================
# Training pilot
# ============================================================

def main() -> None:

    logger.info("=" * 75)
    logger.info("JAMSHID 12M TRAINING EXPERIMENT")
    logger.info("=" * 75)

    # --------------------------------------------------------
    # 1. Environment
    # --------------------------------------------------------

    hardware = inspect_hardware()

    device = torch.device("cuda")

    torch.backends.cuda.matmul.allow_tf32 = True

    # Keep cuDNN TF32 setting explicit.
    torch.backends.cudnn.allow_tf32 = True

    # --------------------------------------------------------
    # 2. Dataset metadata and verification
    # --------------------------------------------------------

    manifest, verification = load_metadata()

    train_info = manifest["splits"]["train"]

    validation_info = manifest["splits"]["validation"]

    if train_info["context_length"] != CONTEXT_LENGTH:
        raise RuntimeError(
            "Train context length mismatch."
        )

    if validation_info["context_length"] != CONTEXT_LENGTH:
        raise RuntimeError(
            "Validation context length mismatch."
        )

    logger.info("Dataset metadata loaded.")

    logger.info(
        "Train documents: %s",
        f"{train_info['documents']:,}",
    )

    logger.info(
        "Train tokens: %s",
        f"{train_info['total_tokens']:,}",
    )

    logger.info(
        "Validation documents: %s",
        f"{validation_info['documents']:,}",
    )

    logger.info(
        "Validation tokens: %s",
        f"{validation_info['total_tokens']:,}",
    )

    # --------------------------------------------------------
    # 3. Dataset fingerprints
    # --------------------------------------------------------

    tokenized_manifest_path = (
        DATA_DIR / "manifest.json"
    )

    if not tokenized_manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: "
            f"{tokenized_manifest_path}"
        )

    dataset_manifest_hash = sha256_file(
        tokenized_manifest_path
    )

    dataset_files = {
        "train": hash_dataset_file(
            train_info["file"]
        ),

        "validation": hash_dataset_file(
            validation_info["file"]
        ),
    }

    logger.info(
        "Dataset fingerprints generated."
    )

    # --------------------------------------------------------
    # 4. Model
    # --------------------------------------------------------

    set_seed(SEED)

    model, model_config = create_model(
        device
    )

    run_config = get_run_config(
        model_config=model_config,

        dataset_manifest_hash=dataset_manifest_hash,

        dataset_files=dataset_files,

        hardware=hardware,
    )

    # --------------------------------------------------------
    # 5. Optimizer and GradScaler
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,
    )

    scaler = create_grad_scaler()

    logger.info(
        "Precision: %s",
        PRECISION.upper(),
    )

    logger.info(
        "GradScaler enabled: %s",
        scaler.is_enabled(),
    )

    logger.info(
        "Initial GradScaler scale: %s",
        scaler.get_scale(),
    )

    # --------------------------------------------------------
    # 6. Validation loader
    # --------------------------------------------------------

    validation_loader = create_validation_loader(
        manifest
    )

    # --------------------------------------------------------
    # 7. Resume or initialize
    # --------------------------------------------------------

    checkpoint = load_checkpoint(
        model,
        optimizer,
        scaler,
        run_config,
    )

    reconcile_metrics(
        checkpoint
    )

    if checkpoint is None:

        global_step = 0

        optimizer_steps = 0

        epoch = 0

        sampler_offset = 0

        best_val_loss = float("inf")

        skipped_updates = 0

        elapsed_before_resume = 0.0

        last_validation = None

        logger.info(
            "Starting a new experiment."
        )

    else:

        global_step = int(
            checkpoint["global_step"]
        )

        optimizer_steps = int(
            checkpoint["optimizer_steps"]
        )

        epoch = int(
            checkpoint["epoch"]
        )

        sampler_offset = int(
            checkpoint["sampler_offset"]
        )

        best_val_loss = float(
            checkpoint["best_val_loss"]
        )

        skipped_updates = int(
            checkpoint["skipped_updates"]
        )

        runtime_state = checkpoint["runtime_state"]

        elapsed_before_resume = float(
            runtime_state.get("elapsed_seconds", 0.0)
        )

        last_validation = runtime_state.get(
            "last_validation_loss"
        )

        if checkpoint.get("completed", False):

            logger.info(
                "This experiment has already completed."
            )

            if not SUMMARY_PATH.exists():

                recover_summary_from_checkpoint(
                    checkpoint,
                    model,
                    model_config,
                    hardware,
                )

            else:

                logger.info(
                    "Summary already exists: %s",
                    SUMMARY_PATH,
                )

            return

    # --------------------------------------------------------
    # 8. Timing starts after initialization/resume
    # --------------------------------------------------------

    process_start = time.perf_counter()

    # --------------------------------------------------------
    # 9. Initial validation
    # --------------------------------------------------------

    if checkpoint is None:

        logger.info("=" * 75)
        logger.info("INITIAL VALIDATION")

        initial_validation = evaluate(
            model,
            validation_loader,
            device,
        )

        best_val_loss = float(
            initial_validation["loss"]
        )

        last_validation = best_val_loss

        logger.info(
            "Initial Validation Loss: %.6f",
            best_val_loss,
        )

        logger.info(
            "Initial Validation Perplexity: %.3f",
            initial_validation["perplexity"],
        )

        logger.info(
            "Validation batches: %s",
            f"{initial_validation['batches']:,}",
        )

        logger.info(
            "Validation tokens: %s",
            f"{initial_validation['tokens']:,}",
        )

        log_metric({
            "type": "validation",

            "global_step": 0,

            "optimizer_steps": 0,

            "best_validation_loss": best_val_loss,

            "improved": True,

            **initial_validation,
        })

        runtime_state = get_runtime_state(
            hardware,
            process_start,
            elapsed_before_resume,
            last_validation,
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            run_config=run_config,
            global_step=0,
            optimizer_steps=0,
            epoch=0,
            sampler_offset=0,
            best_val_loss=best_val_loss,
            skipped_updates=0,
            completed=False,
            is_best=True,
            runtime_state=runtime_state,
        )

    # --------------------------------------------------------
    # 10. Train loader
    # --------------------------------------------------------

    train_loader = create_train_loader(
        manifest,
        epoch,
        sampler_offset,
    )

    train_iterator = iter(
        train_loader
    )

    logger.info("=" * 75)
    logger.info("TRAINING START")

    logger.info(
        "Max steps: %s",
        f"{MAX_STEPS:,}",
    )

    logger.info(
        "Starting step: %s",
        f"{global_step:,}",
    )

    logger.info(
        "Batch size: %d",
        BATCH_SIZE,
    )

    logger.info(
        "Context length: %d",
        CONTEXT_LENGTH,
    )

    logger.info(
        "Learning rate: %.8f",
        LEARNING_RATE,
    )

    logger.info(
        "Warmup steps: %d",
        WARMUP_STEPS,
    )

    logger.info(
        "Validation batches: %s",
        EVAL_BATCHES if EVAL_BATCHES is not None else "ALL",
    )

    logger.info("=" * 75)

    model.train()

    # --------------------------------------------------------
    # 11. Monitoring state
    # --------------------------------------------------------

    window_losses = []

    window_grad_norms = []

    window_tokens = 0

    window_start = time.perf_counter()

    # ========================================================
    # Main training loop
    # ========================================================

    while global_step < MAX_STEPS:

        try:

            x, y = next(train_iterator)

        except StopIteration:

            epoch += 1

            sampler_offset = 0

            logger.info(
                "Starting epoch: %d",
                epoch,
            )

            train_loader = create_train_loader(
                manifest,
                epoch,
                sampler_offset,
            )

            train_iterator = iter(
                train_loader
            )

            try:
                x, y = next(train_iterator)

            except StopIteration as exc:
                raise RuntimeError(
                    "Train DataLoader produced no batches. "
                    "Check dataset size and batch_size."
                ) from exc

        # ----------------------------------------------------
        # Learning rate
        # ----------------------------------------------------

        current_lr = update_learning_rate(
            optimizer,
            optimizer_steps,
        )

        # ----------------------------------------------------
        # One training update
        # ----------------------------------------------------

        result = train_step(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            x=x,
            y=y,
            device=device,
        )

        global_step += 1

        # Advance sampler even if GradScaler skipped the update.
        # The batch was consumed and must not be repeated.
        sampler_offset += BATCH_SIZE

        if result["optimizer_skipped"]:

            skipped_updates += 1

        else:

            optimizer_steps += 1

        window_tokens += (
            x.shape[0] * x.shape[1]
        )

        window_losses.append(
            result["loss"]
        )

        if result["grad_norm"] is not None:
            window_grad_norms.append(
                result["grad_norm"]
            )

        # ----------------------------------------------------
        # Interval logging
        # ----------------------------------------------------

        if (
            global_step % LOG_INTERVAL == 0
            or global_step == MAX_STEPS
        ):

            elapsed = max(
                time.perf_counter() - window_start,
                1e-9,
            )

            tokens_per_second = (
                window_tokens / elapsed
            )

            average_loss = float(
                np.mean(window_losses)
            )

            average_grad_norm = (
                float(np.mean(window_grad_norms))
                if window_grad_norms
                else None
            )

            logger.info(
                "STEP %d/%d | "
                "loss=%.6f | "
                "grad_norm=%s | "
                "lr=%.8f | "
                "tokens/s=%.0f | "
                "scale=%.0f | "
                "skipped=%d",
                global_step,
                MAX_STEPS,
                average_loss,
                (
                    f"{average_grad_norm:.5f}"
                    if average_grad_norm is not None
                    else "N/A"
                ),
                current_lr,
                tokens_per_second,
                result["scale"],
                skipped_updates,
            )

            log_metric({
                "type": "training",

                "global_step": global_step,

                "optimizer_steps": optimizer_steps,

                "epoch": epoch,

                "sampler_offset": sampler_offset,

                "learning_rate": current_lr,

                "loss": average_loss,

                "gradient_norm": average_grad_norm,

                "tokens_per_second": tokens_per_second,

                "tokens_processed": window_tokens,

                "grad_scaler_scale": result["scale"],

                "skipped_updates": skipped_updates,

                "elapsed_seconds": elapsed,
            })

            window_losses.clear()

            window_grad_norms.clear()

            window_tokens = 0

            window_start = time.perf_counter()

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        evaluation_due = (
            global_step % EVAL_INTERVAL == 0
            or global_step == MAX_STEPS
        )

        is_best = False

        if evaluation_due:

            logger.info("=" * 75)

            logger.info(
                "VALIDATION AT STEP %d",
                global_step,
            )

            validation = evaluate(
                model,
                validation_loader,
                device,
            )

            validation_loss = float(
                validation["loss"]
            )

            improvement = (
                validation_loss < best_val_loss
            )

            if improvement:

                best_val_loss = validation_loss

                is_best = True

            last_validation = validation_loss

            logger.info(
                "Validation Loss: %.6f",
                validation_loss,
            )

            logger.info(
                "Validation Perplexity: %.3f",
                validation["perplexity"],
            )

            logger.info(
                "Validation batches: %s",
                f"{validation['batches']:,}",
            )

            logger.info(
                "Validation tokens: %s",
                f"{validation['tokens']:,}",
            )

            logger.info(
                "Validation time: %.2f seconds",
                validation["elapsed_seconds"],
            )

            logger.info(
                "Best Validation Loss: %.6f",
                best_val_loss,
            )

            logger.info(
                "Improved: %s",
                improvement,
            )

            log_metric({
                "type": "validation",

                "global_step": global_step,

                "optimizer_steps": optimizer_steps,

                "best_validation_loss": best_val_loss,

                "improved": improvement,

                **validation,
            })

        # ----------------------------------------------------
        # Checkpoint
        # ----------------------------------------------------

        checkpoint_due = (
            global_step % CHECKPOINT_INTERVAL == 0
        )

        final_step = (
            global_step >= MAX_STEPS
        )

        if (
            evaluation_due
            or checkpoint_due
            or final_step
        ):

            torch.cuda.synchronize()

            runtime_state = get_runtime_state(
                hardware,
                process_start,
                elapsed_before_resume,
                last_validation,
            )

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                run_config=run_config,
                global_step=global_step,
                optimizer_steps=optimizer_steps,
                epoch=epoch,
                sampler_offset=sampler_offset,
                best_val_loss=best_val_loss,
                skipped_updates=skipped_updates,
                completed=final_step,
                is_best=is_best,
                runtime_state=runtime_state,
            )

        del x
        del y

    # ========================================================
    # Final summary
    # ========================================================

    torch.cuda.synchronize()

    final_runtime_state = get_runtime_state(
        hardware,
        process_start,
        elapsed_before_resume,
        last_validation,
    )

    summary = build_summary(
        model_parameters=model.num_parameters(),

        model_config=model_config,

        hardware=hardware,

        global_step=global_step,

        optimizer_steps=optimizer_steps,

        skipped_updates=skipped_updates,

        best_val_loss=best_val_loss,

        last_validation_loss=last_validation,

        elapsed_seconds=final_runtime_state[
            "elapsed_seconds"
        ],

        peak_allocated_bytes=final_runtime_state[
            "peak_allocated_bytes"
        ],

        peak_reserved_bytes=final_runtime_state[
            "peak_reserved_bytes"
        ],
    )

    write_json_atomic(
        SUMMARY_PATH,
        summary,
    )

    logger.info("=" * 75)
    logger.info("TRAINING EXPERIMENT COMPLETED")

    logger.info(
        "Global steps: %s",
        f"{global_step:,}",
    )

    logger.info(
        "Successful optimizer steps: %s",
        f"{optimizer_steps:,}",
    )

    logger.info(
        "Skipped updates: %d",
        skipped_updates,
    )

    logger.info(
        "Best validation loss: %.6f",
        best_val_loss,
    )

    logger.info(
        "Last validation loss: %s",
        (
            f"{last_validation:.6f}"
            if last_validation is not None
            else "N/A"
        ),
    )

    logger.info(
        "Peak allocated VRAM: %.2f MiB",
        final_runtime_state[
            "peak_allocated_bytes"
        ] / (1024 ** 2),
    )

    logger.info(
        "Peak reserved VRAM: %.2f MiB",
        final_runtime_state[
            "peak_reserved_bytes"
        ] / (1024 ** 2),
    )

    logger.info(
        "Cumulative elapsed time: %.2f seconds",
        final_runtime_state["elapsed_seconds"],
    )

    logger.info(
        "Run directory: %s",
        RUN_DIR,
    )

    logger.info(
        "Summary: %s",
        SUMMARY_PATH,
    )

    logger.info("=" * 75)

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    train_loader = None
    train_iterator = None
    validation_loader = None

    gc.collect()

    torch.cuda.empty_cache()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        logger.warning(
            "Training interrupted by user. "
            "The latest completed checkpoint remains available."
        )

        raise

    except Exception:

        logger.exception(
            "Training failed."
        )

        raise