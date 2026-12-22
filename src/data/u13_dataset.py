"""U13 bit-packed token dataset.

Adapted from the legacy ``dataset_builder/v0.1/jamshid_dataloader.py``.
The format (``jamshid-u13-bitpacked-v1``) is a continuous stream of 13-bit
little-endian, least-significant-bit-first tokens over an 8192-token
vocabulary (1.625 bytes per token, random access, memory-mapped).

Additions over the legacy loader:
- configurable paths (no hardcoded absolute paths),
- optional subset support (``max_tokens``) for pilot smoke runs,
- metadata validation kept, but optional (``validate=False`` for subsets),
- identical decode logic and X/Y shift contract
  (``x = tokens[:, :-1]``, ``y = tokens[:, 1:]``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("jamshid_lab.data")

BIT_WIDTH = 13
BIT_MASK = (1 << BIT_WIDTH) - 1
EXPECTED_FORMAT = "jamshid-u13-bitpacked-v1"
SPLITS = ("train", "validation", "test")


class U13ValidationError(RuntimeError):
    """Raised when manifest / verification metadata is missing or invalid."""


def load_manifest(dataset_dir: str | Path) -> dict:
    manifest_path = Path(dataset_dir) / "manifest.json"
    if not manifest_path.exists():
        raise U13ValidationError(f"manifest.json not found in {dataset_dir}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_verification(dataset_dir: str | Path) -> dict:
    verification_path = Path(dataset_dir) / "verification_report.json"
    if not verification_path.exists():
        raise U13ValidationError(
            f"verification_report.json not found in {dataset_dir}"
        )
    with verification_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_dataset_metadata(
    dataset_dir: str | Path,
    vocab_size: int = 8192,
    eos_id: int = 8191,
) -> tuple[dict, dict]:
    """Enforce manifest + verification consistency (legacy checks)."""
    manifest = load_manifest(dataset_dir)
    verification = load_verification(dataset_dir)

    if manifest.get("format") != EXPECTED_FORMAT:
        raise U13ValidationError(
            f"Unexpected tokenized dataset format: {manifest.get('format')!r}"
        )
    if manifest.get("storage", {}).get("bit_width") != BIT_WIDTH:
        raise U13ValidationError("Bit width does not match the reader (13).")
    if manifest.get("tokenizer", {}).get("vocab_size") != vocab_size:
        raise U13ValidationError("Vocabulary size mismatch with manifest.")
    if manifest.get("tokenizer", {}).get("eos_id") != eos_id:
        raise U13ValidationError("EOS id mismatch with manifest.")
    if not verification.get("verified", False):
        raise U13ValidationError("Tokenized dataset has not passed verification.")
    manifest_splits = manifest.get("splits", {})
    verification_splits = verification.get("splits", {})
    # Training and validation are required; test is an optional holdout split.
    for split in ("train", "validation"):
        if split not in manifest_splits:
            raise U13ValidationError(f"Missing split in manifest: {split}")
    for split in SPLITS:
        if split not in manifest_splits:
            if split == "test":
                continue
            raise U13ValidationError(f"Missing split in manifest: {split}")
        verified_split = verification_splits.get(split, {})
        if not verified_split.get("verified", False):
            raise U13ValidationError(f"Split not verified: {split}")
        if not verified_split.get("sha256_matches", False):
            raise U13ValidationError(f"SHA-256 verification failed: {split}")
        if verified_split.get("tokens") != manifest_splits[split]["total_tokens"]:
            raise U13ValidationError(f"Token count mismatch for {split}.")

    logger.info("Manifest and verification report validated.")
    return manifest, verification


class U13Dataset(Dataset):
    """Memory-mapped 13-bit packed token windows.

    Each item is a ``context_length + 1`` token window; consecutive windows
    start ``stride`` tokens apart. The DataLoader collate produces
    ``(x, y)`` with the one-token shift.
    """

    def __init__(
        self,
        path: str | Path,
        token_count: int,
        context_length: int = 512,
        stride: int | None = None,
        max_tokens: int = 0,
        vocab_size: int = 8192,
    ):
        self.path = Path(path)
        self.context_length = int(context_length)
        self.sample_length = self.context_length + 1
        self.stride = int(self.context_length if stride is None else stride)
        self.vocab_size = int(vocab_size)
        # Subset support: clamp the token stream for pilot smoke runs.
        self.token_count = int(token_count)
        if self.token_count < 0:
            raise ValueError("token_count cannot be negative")
        if not 2 <= self.vocab_size <= (1 << BIT_WIDTH):
            raise ValueError(f"vocab_size must be in [2, {1 << BIT_WIDTH}]")
        if max_tokens and max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")
        if max_tokens and max_tokens > 0:
            self.token_count = min(self.token_count, int(max_tokens))

        if self.context_length <= 0:
            raise ValueError("Invalid context length.")
        if self.stride <= 0:
            raise ValueError("Invalid stride.")
        if self.stride > self.sample_length:
            raise ValueError("Stride cannot exceed sample length.")
        if not self.path.is_file():
            raise FileNotFoundError(f"Dataset split is not a regular file: {self.path}")

        expected_bytes = (self.token_count * BIT_WIDTH + 7) // 8
        actual_bytes = self.path.stat().st_size
        if actual_bytes < expected_bytes:
            raise U13ValidationError(
                f"Packed file smaller than metadata requires.\n"
                f"File: {self.path}\n"
                f"Required: {expected_bytes} bytes (for {self.token_count} tokens)\n"
                f"Actual: {actual_bytes} bytes"
            )

        self.block_count = max(
            0, (self.token_count - self.sample_length) // self.stride + 1
        )
        if self.block_count == 0:
            raise U13ValidationError(
                f"Split {self.path.name} has {self.token_count} tokens, "
                f"not enough for one {self.sample_length}-token window."
            )
        self._raw = None  # opened lazily per worker (never pickled)

    def __len__(self) -> int:
        return self.block_count

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"U13Dataset(path={self.path.name!r}, tokens={self.token_count:,}, "
            f"context={self.context_length}, blocks={self.block_count:,})"
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_raw"] = None  # never pickle a live memory map
        return state

    def _open(self) -> np.memmap:
        if self._raw is None:
            self._raw = np.memmap(self.path, mode="r", dtype=np.uint8)
        return self._raw

    def _decode_indices(self, indices) -> np.ndarray:
        """Decode several 13-bit windows -> uint16 [B, context_length + 1]."""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("Block indices must be one-dimensional.")
        if indices.size == 0:
            return np.empty((0, self.sample_length), dtype=np.uint16)
        if np.any(indices < 0):
            raise IndexError("Negative block index.")
        if np.any(indices >= self.block_count):
            raise IndexError("Block index exceeds dataset length.")

        raw = self._open()
        starts = indices * self.stride
        offsets = np.arange(self.sample_length, dtype=np.int64)
        positions = starts[:, None] + offsets[None, :]
        bit_positions = positions * BIT_WIDTH
        byte_indices = bit_positions >> 3
        shifts = (bit_positions & 7).astype(np.uint32)

        byte0 = raw[byte_indices].astype(np.uint32)
        byte1 = np.zeros_like(byte0, dtype=np.uint32)
        byte2 = np.zeros_like(byte0, dtype=np.uint32)
        index1 = byte_indices + 1
        index2 = byte_indices + 2
        valid1 = index1 < raw.size
        valid2 = index2 < raw.size
        byte1[valid1] = raw[index1[valid1]]
        byte2[valid2] = raw[index2[valid2]]

        packed = byte0 | (byte1 << 8) | (byte2 << 16)
        decoded = ((packed >> shifts) & BIT_MASK).astype(np.uint16)
        if np.any(decoded >= self.vocab_size):
            raise U13ValidationError("Decoded token ID exceeds vocabulary size.")
        return decoded

    def __getitems__(self, indices):
        windows = self._decode_indices(indices)
        return [windows[index] for index in range(len(windows))]

    def __getitem__(self, index: int) -> np.ndarray:
        return self._decode_indices([index])[0]


def collate_token_windows(batch):
    """[B, L+1] windows -> (x [B, L], y [B, L]) int64 next-token pair."""
    windows = np.stack(batch, axis=0).astype(np.int64, copy=False)
    tokens = torch.from_numpy(windows)
    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()
    return x, y


def split_token_counts(dataset_dir: str | Path) -> dict[str, int]:
    """Total token count per split from the manifest (no validation)."""
    manifest = load_manifest(dataset_dir)
    return {
        split: int(info["total_tokens"])
        for split, info in manifest["splits"].items()
    }
