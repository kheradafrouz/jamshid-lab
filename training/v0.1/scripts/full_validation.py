
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler


# ============================================================
# Paths
# ============================================================

LABORATORY_ROOT = Path(
    r"E:\Project\Jamshid\laboratory"
)

PROJECT_ROOT = Path(
    r"E:\Project\Jamshid"
)

CHECKPOINT_PATH = Path(
    r"E:\Project\Jamshid\laboratory\training\v0.1"
    r"\runs\jamshid_12m_v0_0_1\experiment_004\best.pt"
)

OUTPUT_PATH = Path(
    r"E:\Project\Jamshid\laboratory\training\v0.1"
    r"\runs\jamshid_12m_v0_0_1\experiment_004"
    r"\full_validation.json"
)

MODEL_ROOT = (
    LABORATORY_ROOT
    / "architecture"
    / "jamshid_12m_v0_0_1"
)

DATALOADER_ROOT = (
    LABORATORY_ROOT
    / "dataset_builder"
    / "v0.1"
)

sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(DATALOADER_ROOT))


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 24
NUM_WORKERS = 0
EVAL_BATCHES = None
SEED = 42
CONTEXT_LENGTH = 512

USE_FP16 = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Imports from Jamshid
# ============================================================

from jamshid import GPT2Config, GPT2Model

from jamshid_dataloader import (
    load_metadata,
    JamshidU13Dataset,
    collate_token_windows,
)


# ============================================================
# Sampler
# ============================================================

class ResumableRandomSampler(Sampler[int]):

    def __init__(
        self,
        data_source,
        seed: int,
        start_index: int = 0,
    ):
        self.data_source = data_source
        self.seed = int(seed)
        self.start_index = int(start_index)

    def __iter__(self):

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        indices = torch.randperm(
            len(self.data_source),
            generator=generator,
        )

        yield from indices[self.start_index:].tolist()

    def __len__(self):
        return len(self.data_source) - self.start_index


# ============================================================
# Checkpoint loading
# ============================================================

def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Checkpoint must contain a dictionary."
        )

    possible_keys = (
        "model_state_dict",
        "state_dict",
        "model",
        "model_weights",
    )

    for key in possible_keys:

        value = checkpoint.get(key)

        if isinstance(value, dict) and value:

            if all(isinstance(k, str) for k in value):
                return value

    # Checkpoint may itself be a state_dict.
    if checkpoint and all(
        isinstance(k, str) for k in checkpoint
    ):
        if any(
            isinstance(v, torch.Tensor)
            for v in checkpoint.values()
        ):
            return checkpoint

    raise RuntimeError(
        "Could not locate model state_dict in checkpoint."
    )


def load_model():

    print("Loading checkpoint...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    state_dict = extract_state_dict(checkpoint)

    # Handle torch.compile checkpoints.
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]

        cleaned_state_dict[key] = value

    config = GPT2Config(
        vocab_size=8192,
        n_positions=512,
        n_embd=256,
        n_layer=12,
        n_head=8,
        dropout=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
    )

    model = GPT2Model(config)

    model.load_state_dict(
        cleaned_state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    print(
        f"Model loaded | "
        f"Parameters: {model.num_parameters():,}"
    )

    return model


# ============================================================
# Validation DataLoader
# ============================================================

def create_validation_loader():

    print("Preparing validation dataset...")

    manifest, verification = load_metadata()

    info = manifest["splits"]["validation"]

    dataset_path = (
        PROJECT_ROOT
        / "dataset"
        / "pre-training"
        / "tokenized_v1"
        / info["file"]
    )

    dataset = JamshidU13Dataset(
        path=dataset_path,
        token_count=info["total_tokens"],
        context_length=CONTEXT_LENGTH,
        stride=CONTEXT_LENGTH,
    )

    expected_blocks = int(
        info["non_overlapping_blocks"]
    )

    if len(dataset) != expected_blocks:
        raise RuntimeError(
            f"Block count mismatch: "
            f"{len(dataset)} != {expected_blocks}"
        )

    sampler = ResumableRandomSampler(
        dataset,
        seed=SEED + 99_999,
        start_index=0,
    )

    loader = DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_token_windows,
    )

    print(f"Validation windows: {len(dataset):,}")
    print(f"Validation batches: {len(loader):,}")
    print(f"Evaluation batches: {EVAL_BATCHES}")

    return loader


# ============================================================
# Full validation
# ============================================================

@torch.inference_mode()
def run_validation(model, loader):

    print("\nStarting matched validation...")

    model.eval()

    total_loss = 0.0
    total_positions = 0
    total_valid_tokens = 0
    evaluated_batches = 0

    start_time = time.perf_counter()

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    iterator = iter(loader)

    for input_ids, labels in iterator:

        input_ids = input_ids.to(
            DEVICE,
            non_blocking=True,
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True,
        )

        use_amp = (
            USE_FP16
            and DEVICE.type == "cuda"
        )

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):

            logits = model(
                input_ids=input_ids
            )["logits"]

        # DataLoader already shifts X and Y.
        # Do NOT shift logits or labels again.

        loss_sum = F.cross_entropy(
            logits.float().reshape(
                -1,
                logits.size(-1),
            ),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )

        total_loss += loss_sum.item()

        # Exact denominator used by training evaluate().
        total_positions += labels.numel()

        total_valid_tokens += (
            labels != -100
        ).sum().item()

        evaluated_batches += 1

        if (
            evaluated_batches % 10 == 0
            or evaluated_batches == len(loader)
        ):

            current_loss = (
                total_loss / total_positions
            )

            print(
                f"Batch {evaluated_batches:>3}/{len(loader)} | "
                f"Loss {current_loss:.6f} | "
                f"Positions {total_positions:,} | "
                f"Valid targets {total_valid_tokens:,}"
            )

    if total_positions == 0:
        raise RuntimeError(
            "No validation positions were processed."
        )

    elapsed = time.perf_counter() - start_time

    training_compatible_loss = (
        total_loss / total_positions
    )

    valid_target_loss = (
        total_loss / total_valid_tokens
        if total_valid_tokens
        else float("nan")
    )

    # Perplexity calculations.
    training_compatible_perplexity = float(
        torch.exp(
            torch.tensor(
                training_compatible_loss,
                dtype=torch.float64,
            )
        ).item()
    )

    valid_target_perplexity = float(
        torch.exp(
            torch.tensor(
                valid_target_loss,
                dtype=torch.float64,
            )
        ).item()
    )

    # GPU memory statistics.
    if DEVICE.type == "cuda":

        peak_allocated_mib = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        peak_reserved_mib = (
            torch.cuda.max_memory_reserved()
            / (1024 ** 2)
        )

    else:

        peak_allocated_mib = None
        peak_reserved_mib = None

    positions_per_second = (
        total_positions / max(elapsed, 1e-9)
    )

    result = {

        "type": "matched_validation",

        "run_name": "jamshid_12m_v0_0_1_experiment_004",

        "checkpoint": str(CHECKPOINT_PATH),

        "device": str(DEVICE),

        "precision": (
            "fp16"
            if USE_FP16 and DEVICE.type == "cuda"
            else "fp32"
        ),

        "validation": {

            "completed": (
                evaluated_batches == len(loader)
            ),

            "batches": evaluated_batches,

            "total_positions": total_positions,

            "valid_target_tokens": total_valid_tokens,

            "training_compatible_loss": (
                training_compatible_loss
            ),

            "valid_target_loss": (
                valid_target_loss
            ),

            "training_compatible_perplexity": (
                training_compatible_perplexity
            ),

            "valid_target_perplexity": (
                valid_target_perplexity
            ),
        },

        "performance": {

            "elapsed_seconds": elapsed,

            "positions_per_second": (
                positions_per_second
            ),

        },

        "hardware": {

            "peak_allocated_mib": (
                peak_allocated_mib
            ),

            "peak_reserved_mib": (
                peak_reserved_mib
            ),

        },
    }

    return result


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 65)
    print("JAMSHID 12M - FULL VALIDATION")
    print("=" * 65)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = load_model()

    loader = create_validation_loader()

    result = run_validation(
        model,
        loader,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    validation = result["validation"]
    performance = result["performance"]
    hardware = result["hardware"]

    print("\n" + "=" * 65)
    print("FULL VALIDATION COMPLETED")
    print("=" * 65)

    print(
        f"Validation loss : "
        f"{validation['training_compatible_loss']:.8f}"
    )

    print(
        f"Valid target loss: "
        f"{validation['valid_target_loss']:.8f}"
    )

    print(
        f"Perplexity      : "
        f"{validation['training_compatible_perplexity']:.4f}"
    )

    print(
        f"Valid target PPL: "
        f"{validation['valid_target_perplexity']:.4f}"
    )

    print(
        f"Valid tokens    : "
        f"{validation['valid_target_tokens']:,}"
    )

    print(
        f"Total positions : "
        f"{validation['total_positions']:,}"
    )

    print(
        f"Elapsed         : "
        f"{performance['elapsed_seconds']:.2f}s"
    )

    print(
        f"Positions/sec   : "
        f"{performance['positions_per_second']:,.2f}"
    )

    if DEVICE.type == "cuda":

        print(
            f"Peak allocated  : "
            f"{hardware['peak_allocated_mib']:.2f} MiB"
        )

        print(
            f"Peak reserved   : "
            f"{hardware['peak_reserved_mib']:.2f} MiB"
        )

    print(
        f"\nResult saved to:\n{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
