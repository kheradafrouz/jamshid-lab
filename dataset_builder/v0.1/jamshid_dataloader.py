
from __future__ import annotations

import json
import logging
import os

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path(
    r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1"
)

MANIFEST_PATH = DATA_DIR / "manifest.json"
VERIFICATION_PATH = DATA_DIR / "verification_report.json"

BIT_WIDTH = 13
BIT_MASK = (1 << BIT_WIDTH) - 1

VOCAB_SIZE = 8192
EOS_ID = 8191

BATCH_SIZE = 24
NUM_WORKERS = 8
PREFETCH_FACTOR = 3

PIN_MEMORY = True

RANDOM_SEED = 42

EXPECTED_FORMAT = "jamshid-u13-bitpacked-v1"

SPLITS = (
    "train",
    "validation",
    "test",
)


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("jamshid.dataloader")


# ============================================================
# Metadata validation
# ============================================================

def load_json(path: Path) -> dict:

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def load_metadata() -> tuple[dict, dict]:

    manifest = load_json(MANIFEST_PATH)

    verification = load_json(
        VERIFICATION_PATH
    )

    if manifest.get("format") != EXPECTED_FORMAT:

        raise RuntimeError(
            "Unexpected tokenized dataset format."
        )

    if manifest["storage"]["bit_width"] != BIT_WIDTH:

        raise RuntimeError(
            "Bit width does not match the DataLoader."
        )

    if manifest["tokenizer"]["vocab_size"] != VOCAB_SIZE:

        raise RuntimeError(
            "Vocabulary size mismatch."
        )

    if manifest["tokenizer"]["eos_id"] != EOS_ID:

        raise RuntimeError(
            "EOS ID mismatch."
        )

    if not verification.get("verified", False):

        raise RuntimeError(
            "Tokenized dataset has not passed verification."
        )

    if verification.get("format") != EXPECTED_FORMAT:

        raise RuntimeError(
            "Verification report format mismatch."
        )

    for split in SPLITS:

        if split not in manifest["splits"]:

            raise RuntimeError(
                f"Missing split in manifest: {split}"
            )

        if split not in verification["splits"]:

            raise RuntimeError(
                f"Missing split in verification report: {split}"
            )

        verified_split = verification["splits"][split]

        if not verified_split.get("verified", False):

            raise RuntimeError(
                f"Split has not been verified: {split}"
            )

        if not verified_split.get("sha256_matches", False):

            raise RuntimeError(
                f"SHA-256 verification failed: {split}"
            )

        if not verified_split.get("padding_bits_valid", False):

            raise RuntimeError(
                f"Padding verification failed: {split}"
            )

        if (
            verified_split["tokens"]
            != manifest["splits"][split]["total_tokens"]
        ):

            raise RuntimeError(
                f"Token count mismatch for {split}."
            )

    logger.info(
        "Manifest and verification report validated."
    )

    return manifest, verification


# ============================================================
# Packed 13-bit Dataset
# ============================================================

class JamshidU13Dataset(Dataset):

    def __init__(
        self,
        path: Path,
        token_count: int,
        context_length: int = 512,
        stride: int | None = None,
    ):

        self.path = Path(path)

        self.token_count = int(token_count)

        self.context_length = int(
            context_length
        )

        self.sample_length = (
            self.context_length + 1
        )

        # A stride equal to context length makes
        # consecutive blocks share exactly one token.
        self.stride = (
            self.context_length
            if stride is None
            else int(stride)
        )

        if self.context_length <= 0:
            raise ValueError("Invalid context length.")

        if self.stride <= 0:
            raise ValueError("Invalid stride.")

        if self.stride > self.sample_length:
            raise ValueError(
                "Stride cannot exceed sample length."
            )

        if not self.path.exists():
            raise FileNotFoundError(self.path)

        expected_bytes = (
            self.token_count * BIT_WIDTH + 7
        ) // 8

        actual_bytes = self.path.stat().st_size

        if actual_bytes != expected_bytes:

            raise RuntimeError(
                f"Packed file size mismatch.\n"
                f"File: {self.path}\n"
                f"Expected: {expected_bytes}\n"
                f"Actual: {actual_bytes}"
            )

        # Number of complete windows.
        #
        # Each window reads:
        #     context_length + 1 tokens
        #
        # The next window begins stride tokens later.
        self.block_count = (
            max(
                0,
                (self.token_count - self.sample_length)
                // self.stride + 1,
            )
        )

        # Keep the byte array as a memory-mapped file.
        # Each DataLoader worker opens its own mapping lazily.
        self._raw = None

    # --------------------------------------------------------
    # Dataset metadata
    # --------------------------------------------------------

    def __len__(self) -> int:
        return self.block_count

    def __repr__(self) -> str:

        return (
            f"JamshidU13Dataset("
            f"path={self.path.name!r}, "
            f"tokens={self.token_count:,}, "
            f"context={self.context_length}, "
            f"blocks={self.block_count:,})"
        )

    # --------------------------------------------------------
    # Windows multiprocessing support
    # --------------------------------------------------------

    def __getstate__(self):

        state = self.__dict__.copy()

        # Never pickle a live memory map.
        state["_raw"] = None

        return state

    # --------------------------------------------------------
    # Memory mapping
    # --------------------------------------------------------

    def _open(self):

        if self._raw is None:

            self._raw = np.memmap(
                self.path,
                mode="r",
                dtype=np.uint8,
            )

        return self._raw

    # --------------------------------------------------------
    # Batch decoder
    # --------------------------------------------------------

    def _decode_indices(
        self,
        indices,
    ) -> np.ndarray:
        """
        Decode multiple 13-bit token windows.

        Input:
            indices: block indices, shape [B]

        Output:
            uint16 token windows, shape [B, 513]

        Bit order:
            little-endian, least-significant-bit first.
        """

        indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        if indices.ndim != 1:

            raise ValueError(
                "Block indices must be one-dimensional."
            )

        if indices.size == 0:

            return np.empty(
                (0, self.sample_length),
                dtype=np.uint16,
            )

        if np.any(indices < 0):

            raise IndexError(
                "Negative block index."
            )

        if np.any(indices >= self.block_count):

            raise IndexError(
                "Block index exceeds dataset length."
            )

        raw = self._open()

        # ----------------------------------------------------
        # Calculate token positions
        # ----------------------------------------------------

        starts = (
            indices * self.stride
        )

        offsets = np.arange(
            self.sample_length,
            dtype=np.int64,
        )

        positions = (
            starts[:, None] + offsets[None, :]
        )

        bit_positions = (
            positions * BIT_WIDTH
        )

        byte_indices = (
            bit_positions >> 3
        )

        shifts = (
            bit_positions & 7
        ).astype(np.uint32)

        # ----------------------------------------------------
        # Gather the three bytes needed by each token.
        #
        # The final token can overlap the last file byte.
        # Out-of-range upper bytes must be treated as zero.
        # ----------------------------------------------------

        byte0 = raw[
            byte_indices
        ].astype(np.uint32)

        byte1 = np.zeros_like(
            byte0,
            dtype=np.uint32,
        )

        byte2 = np.zeros_like(
            byte0,
            dtype=np.uint32,
        )

        index1 = byte_indices + 1
        index2 = byte_indices + 2

        valid1 = index1 < raw.size
        valid2 = index2 < raw.size

        byte1[valid1] = raw[
            index1[valid1]
        ]

        byte2[valid2] = raw[
            index2[valid2]
        ]

        # ----------------------------------------------------
        # Assemble 24-bit values and extract 13-bit IDs.
        # ----------------------------------------------------

        packed = (
            byte0
            | (byte1 << 8)
            | (byte2 << 16)
        )

        decoded = (
            (packed >> shifts) & BIT_MASK
        ).astype(np.uint16)

        if np.any(decoded >= VOCAB_SIZE):

            raise RuntimeError(
                "Decoded token ID exceeds vocabulary size."
            )

        return decoded

    # --------------------------------------------------------
    # PyTorch optimized batch fetching
    # --------------------------------------------------------

    def __getitems__(
        self,
        indices,
    ):
        """
        PyTorch can pass a complete batch of indices here.

        This avoids decoding each sample independently.
        """

        windows = self._decode_indices(
            indices
        )

        return [
            windows[index]
            for index in range(len(windows))
        ]

    # --------------------------------------------------------
    # Single-item fallback
    # --------------------------------------------------------

    def __getitem__(
        self,
        index: int,
    ) -> np.ndarray:

        windows = self._decode_indices(
            [index]
        )

        return windows[0]


# ============================================================
# Collate
# ============================================================

def collate_token_windows(
    batch,
):
    """
    Convert [B, 513] windows to next-token pairs.

    X:
        tokens[:, 0:512]

    Y:
        tokens[:, 1:513]

    Returns:
        x: torch.int64 [B, 512]
        y: torch.int64 [B, 512]
    """

    windows = np.stack(
        batch,
        axis=0,
    )

    # PyTorch model embeddings expect integer token IDs.
    windows = windows.astype(
        np.int64,
        copy=False,
    )

    tokens = torch.from_numpy(
        windows
    )

    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()

    return x, y


# ============================================================
# Worker initialization
# ============================================================

def seed_worker(worker_id: int) -> None:

    seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(seed)


# ============================================================
# DataLoader factory
# ============================================================

def create_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    seed: int = RANDOM_SEED,
    pin_memory: bool | None = None,
) -> dict:

    if batch_size <= 0:

        raise ValueError(
            "batch_size must be greater than zero."
        )

    if num_workers < 0:

        raise ValueError(
            "num_workers cannot be negative."
        )

    manifest, verification = load_metadata()

    if pin_memory is None:

        pin_memory = (
            PIN_MEMORY
            and torch.cuda.is_available()
        )

    loaders = {}

    logger.info("=" * 70)
    logger.info("CREATING JAMSHID DATALOADERS")
    logger.info("Batch size: %s", batch_size)
    logger.info("Workers: %s", num_workers)
    logger.info("Pin memory: %s", pin_memory)
    logger.info("=" * 70)

    for split in SPLITS:

        info = manifest["splits"][split]

        path = (
            DATA_DIR / info["file"]
        )

        context_length = int(
            info["context_length"]
        )

        if context_length != 512:

            raise RuntimeError(
                f"Unexpected context length for {split}."
            )

        dataset = JamshidU13Dataset(
            path=path,
            token_count=info["total_tokens"],
            context_length=context_length,
            stride=context_length,
        )

        expected_blocks = int(
            info["non_overlapping_blocks"]
        )

        if dataset.block_count != expected_blocks:

            raise RuntimeError(
                f"Block count mismatch for {split}: "
                f"manifest={expected_blocks}, "
                f"dataset={dataset.block_count}"
            )

        generator = torch.Generator()

        generator.manual_seed(
            seed
        )

        loader_kwargs = {
            "dataset": dataset,

            "batch_size": batch_size,

            "shuffle": (
                split == "train"
            ),

            "drop_last": (
                split == "train"
            ),

            "num_workers": num_workers,

            "pin_memory": pin_memory,

            "collate_fn": collate_token_windows,

            "worker_init_fn": seed_worker,

            "generator": generator,
        }

        if num_workers > 0:

            loader_kwargs.update({
                "persistent_workers": True,
                "prefetch_factor": PREFETCH_FACTOR,
            })

        loader = DataLoader(
            **loader_kwargs
        )

        loaders[split] = loader

        logger.info(
            "%s | documents=%s | tokens=%s | "
            "blocks=%s | batches=%s",
            split.upper(),
            f"{info['documents']:,}",
            f"{info['total_tokens']:,}",
            f"{dataset.block_count:,}",
            f"{len(loader):,}",
        )

        logger.info(
            "%s dataset: %s",
            split.upper(),
            dataset,
        )

    logger.info("=" * 70)
    logger.info("ALL DATALOADERS CREATED")
    logger.info("=" * 70)

    return loaders


# ============================================================
# Smoke test
# ============================================================

def smoke_test(
    loaders: dict,
) -> None:

    logger.info("=" * 70)
    logger.info("DATALOADER SMOKE TEST")
    logger.info("=" * 70)

    for split in SPLITS:

        loader = loaders[split]

        iterator = iter(loader)

        try:

            x, y = next(iterator)

        except StopIteration:

            raise RuntimeError(
                f"{split} DataLoader is empty."
            )

        expected_shape = (
            loader.batch_size,
            512,
        )

        if split != "train":

            expected_shape = (
                x.shape[0],
                512,
            )

        if tuple(x.shape) != expected_shape:

            raise RuntimeError(
                f"{split}: Incorrect X shape: {tuple(x.shape)}"
            )

        if tuple(y.shape) != expected_shape:

            raise RuntimeError(
                f"{split}: Incorrect Y shape: {tuple(y.shape)}"
            )

        if x.dtype != torch.int64:

            raise RuntimeError(
                f"{split}: X must be torch.int64."
            )

        if y.dtype != torch.int64:

            raise RuntimeError(
                f"{split}: Y must be torch.int64."
            )

        if int(x.min()) < 0 or int(x.max()) >= VOCAB_SIZE:

            raise RuntimeError(
                f"{split}: Invalid token IDs in X."
            )

        if int(y.min()) < 0 or int(y.max()) >= VOCAB_SIZE:

            raise RuntimeError(
                f"{split}: Invalid token IDs in Y."
            )

        # Verify the one-token shift.
        if not torch.equal(
            y[:, :-1],
            x[:, 1:],
        ):

            raise RuntimeError(
                f"{split}: X/Y shift verification failed."
            )

        eos_in_x = int(
            (x == EOS_ID).sum()
        )

        eos_in_y = int(
            (y == EOS_ID).sum()
        )

        logger.info(
            "%s PASSED | X=%s | Y=%s | "
            "EOS in X=%s | EOS in Y=%s",
            split.upper(),
            tuple(x.shape),
            tuple(y.shape),
            eos_in_x,
            eos_in_y,
        )

        del iterator
        del x
        del y

    logger.info("=" * 70)
    logger.info("ALL DATALOADER SMOKE TESTS PASSED")
    logger.info("=" * 70)


# ============================================================
# Main
# ============================================================

def main() -> None:

    # Smoke test with zero workers.
    # Actual training can use NUM_WORKERS=2 or 4.

    loaders = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
    )

    smoke_test(loaders)

    logger.info(
        "Train batches per epoch: %s",
        f"{len(loaders['train']):,}",
    )

    logger.info(
        "Validation batches: %s",
        f"{len(loaders['validation']):,}",
    )

    logger.info(
        "Test batches: %s",
        f"{len(loaders['test']):,}",
    )


if __name__ == "__main__":
    main()
