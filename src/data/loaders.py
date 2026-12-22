"""DataLoader construction from a DataConfig."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from core.config.base import DataConfig
from .synthetic import synthetic_dataloaders
from .u13_dataset import (
    SPLITS,
    U13ValidationError,
    U13Dataset,
    collate_token_windows,
    load_manifest,
    load_verification,
    validate_dataset_metadata,
)

logger = logging.getLogger("jamshid_lab.data")


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    import numpy as np

    np.random.seed(seed)
    random.seed(seed)


def build_dataloaders(
    config: DataConfig,
    context_length: int | None = None,
) -> dict[str, DataLoader]:
    """Build split dataloaders.

    Synthetic mode (``config.synthetic_enabled``) bypasses the corpus
    entirely. Otherwise the u13 packed dataset is used with manifest
    validation; ``max_tokens_per_split`` clamps each split for pilot smoke
    runs (the manifest itself is never modified).
    """
    config.resolve()
    ctx = int(context_length or config.context_length)
    # If the caller overrides context_length and stride was the automatic
    # non-overlapping default, keep the stride aligned with the new context.
    stride = config.stride
    if context_length is not None and stride == config.context_length:
        stride = ctx

    if config.synthetic_enabled:
        return synthetic_dataloaders(
            config,
            train_batch_size=config.train_batch_size,
            eval_batch_size=config.eval_batch_size,
            num_workers=config.num_workers,
        )

    if config.train_data and config.validation_data:
        return _build_direct_split_loaders(config, ctx, stride)

    if config.validate_manifest:
        manifest, _ = validate_dataset_metadata(
            config.dataset_dir,
            vocab_size=config.vocab_size,
            eos_id=config.eos_id,
        )
    else:
        manifest = load_manifest(config.dataset_dir)

    pin_memory = config.pin_memory and torch.cuda.is_available()
    loaders: dict[str, DataLoader] = {}

    for split in SPLITS:
        if split not in manifest["splits"]:
            if split == "test":
                continue
            raise U13ValidationError(f"Missing split in manifest: {split}")
        info = manifest["splits"][split]
        dataset_root = Path(config.dataset_dir).expanduser().resolve()
        filename = info.get("file")
        if not isinstance(filename, str) or not filename:
            raise U13ValidationError(f"Invalid file entry for split {split!r}.")
        split_path = (dataset_root / filename).resolve()
        if dataset_root not in split_path.parents:
            raise U13ValidationError(
                f"Split path escapes dataset directory: {filename!r}"
            )
        dataset = U13Dataset(
            path=split_path,
            token_count=int(info["total_tokens"]),
            context_length=ctx,
            stride=stride,
            max_tokens=config.max_tokens_per_split,
            vocab_size=config.vocab_size,
        )
        generator = torch.Generator()
        generator.manual_seed(config.seed + (0 if split == "train" else 1))
        kwargs = dict(
            dataset=dataset,
            batch_size=(
                config.train_batch_size if split == "train" else config.eval_batch_size
            ),
            shuffle=(split == "train"),
            drop_last=(split == "train"),
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_token_windows,
            worker_init_fn=_seed_worker,
            generator=generator,
        )
        if config.num_workers > 0:
            kwargs.update(
                persistent_workers=True, prefetch_factor=config.prefetch_factor
            )
        loaders[split] = DataLoader(**kwargs)
        logger.info(
            "%s | tokens=%s | blocks=%s | batches=%s",
            split.upper(),
            f"{dataset.token_count:,}",
            f"{dataset.block_count:,}",
            f"{len(loaders[split]):,}",
        )

    if "train" not in loaders or "validation" not in loaders:
        raise U13ValidationError(
            "At least 'train' and 'validation' splits are required."
        )
    if len(loaders["train"]) == 0:
        raise U13ValidationError(
            "Training split has fewer blocks than one full training batch; "
            "reduce train_batch_size or increase the token subset."
        )
    if len(loaders["validation"]) == 0:
        raise U13ValidationError("Validation split contains no usable batches.")
    return loaders


def _build_direct_split_loaders(config: DataConfig, context_length: int, stride: int):
    """Build loaders from explicit train/validation .u13 files (no manifest)."""
    pin_memory = config.pin_memory and torch.cuda.is_available()
    loaders: dict[str, DataLoader] = {}
    for split, path_text, batch_size, shuffle in (
        ("train", config.train_data, config.train_batch_size, config.shuffle),
        ("validation", config.validation_data, config.eval_batch_size, False),
    ):
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            raise U13ValidationError(f"{split} data file not found: {path}")
        token_count = (path.stat().st_size * 8) // 13
        dataset = U13Dataset(
            path=path,
            token_count=token_count,
            context_length=context_length,
            stride=stride,
            max_tokens=config.max_tokens_per_split,
            vocab_size=config.vocab_size,
        )
        generator = torch.Generator()
        generator.manual_seed(config.seed + (0 if split == "train" else 1))
        kwargs = dict(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=(split == "train"),
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_token_windows,
            worker_init_fn=_seed_worker,
            generator=generator,
        )
        if config.num_workers > 0:
            kwargs.update(persistent_workers=True, prefetch_factor=config.prefetch_factor)
        loaders[split] = DataLoader(**kwargs)
        logger.info(
            "%s | tokens=%s | blocks=%s | batches=%s", split.upper(),
            f"{dataset.token_count:,}", f"{dataset.block_count:,}",
            f"{len(loaders[split]):,}",
        )
    if len(loaders["train"]) == 0:
        raise U13ValidationError("Training split has fewer blocks than one full training batch.")
    if len(loaders["validation"]) == 0:
        raise U13ValidationError("Validation split contains no usable batches.")
    return loaders
