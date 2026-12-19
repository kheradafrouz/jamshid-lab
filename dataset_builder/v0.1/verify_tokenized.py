
from __future__ import annotations

import hashlib
import json
import logging
import time

from pathlib import Path

import numpy as np


# ============================================================
# Configuration
# ============================================================

ROOT = Path(r"E:\Project\Jamshid\dataset\pre-training")

DATA_DIR = ROOT / "tokenized_v1"
MANIFEST_PATH = DATA_DIR / "manifest.json"

BIT_WIDTH = 13
EOS_ID = 8191

CHUNK_TOKENS = 1_000_000


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("jamshid.verify")


# ============================================================
# 13-bit decoder
# ============================================================

def unpack_from_file(
    file,
    start_token: int,
    count: int,
) -> np.ndarray:

    if count <= 0:
        return np.empty(0, dtype=np.uint16)

    bit_start = start_token * BIT_WIDTH

    byte_start, bit_offset = divmod(
        bit_start,
        8,
    )

    byte_count = (
        bit_offset + count * BIT_WIDTH + 7
    ) // 8

    file.seek(byte_start)

    raw = file.read(byte_count)

    if len(raw) != byte_count:
        raise IOError(
            f"Incomplete read at token {start_token}"
        )

    data = np.frombuffer(
        raw,
        dtype=np.uint8,
    ).astype(np.uint32)

    data = np.pad(
        data,
        (0, 2),
        mode="constant",
    )

    positions = (
        bit_offset
        + np.arange(
            count,
            dtype=np.uint64,
        ) * BIT_WIDTH
    )

    byte_indices = (
        positions >> 3
    ).astype(np.int64)

    shifts = (
        positions & 7
    ).astype(np.uint32)

    values = (
        data[byte_indices]
        | (data[byte_indices + 1] << 8)
        | (data[byte_indices + 2] << 16)
    )

    return (
        (values >> shifts) & 8191
    ).astype(np.uint16)


# ============================================================
# SHA-256
# ============================================================

def calculate_sha256(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(
                8 * 1024 * 1024
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# Verify one split
# ============================================================

def verify_split(
    split: str,
    info: dict,
) -> dict:

    path = DATA_DIR / info["file"]

    if not path.exists():
        raise FileNotFoundError(path)

    token_count = int(
        info["total_tokens"]
    )

    expected_documents = int(
        info["documents"]
    )

    expected_eos = int(
        info["eos_tokens"]
    )

    expected_bytes = (
        token_count * BIT_WIDTH + 7
    ) // 8

    actual_bytes = path.stat().st_size

    if actual_bytes != expected_bytes:

        raise RuntimeError(
            f"{split}: File size mismatch. "
            f"Expected={expected_bytes}, actual={actual_bytes}"
        )

    logger.info("=" * 65)
    logger.info("VERIFYING %s", split.upper())
    logger.info("Tokens: %s", f"{token_count:,}")
    logger.info("Expected EOS: %s", f"{expected_eos:,}")
    logger.info("File size: %s bytes", f"{actual_bytes:,}")
    logger.info("=" * 65)

    actual_eos = 0
    tokens_scanned = 0
    minimum_id = 8191
    maximum_id = 0

    start_time = time.perf_counter()

    with path.open("rb") as file:

        for start in range(
            0,
            token_count,
            CHUNK_TOKENS,
        ):

            count = min(
                CHUNK_TOKENS,
                token_count - start,
            )

            ids = unpack_from_file(
                file,
                start,
                count,
            )

            if ids.size != count:
                raise RuntimeError(
                    f"{split}: Token count mismatch."
                )

            chunk_min = int(ids.min())
            chunk_max = int(ids.max())

            minimum_id = min(
                minimum_id,
                chunk_min,
            )

            maximum_id = max(
                maximum_id,
                chunk_max,
            )

            if chunk_min < 0 or chunk_max >= 8192:

                raise RuntimeError(
                    f"{split}: Invalid token ID."
                )

            actual_eos += int(
                np.count_nonzero(ids == EOS_ID)
            )

            tokens_scanned += count

            if (
                tokens_scanned % 50_000_000 < CHUNK_TOKENS
                or tokens_scanned == token_count
            ):

                elapsed = max(
                    time.perf_counter() - start_time,
                    0.001,
                )

                speed = (
                    tokens_scanned / elapsed
                )

                logger.info(
                    "%s | %s/%s | EOS=%s | %.0f tokens/s",
                    split.upper(),
                    f"{tokens_scanned:,}",
                    f"{token_count:,}",
                    f"{actual_eos:,}",
                    speed,
                )

    if tokens_scanned != token_count:
        raise RuntimeError(
            f"{split}: Not all tokens were scanned."
        )

    if actual_eos != expected_eos:
        raise RuntimeError(
            f"{split}: EOS mismatch. "
            f"Expected={expected_eos}, actual={actual_eos}"
        )

    if actual_eos != expected_documents:
        raise RuntimeError(
            f"{split}: EOS count does not equal document count."
        )

    # --------------------------------------------------------
    # Check final unused bits
    # --------------------------------------------------------

    padding_bits = int(
        info["final_padding_bits"]
    )

    if padding_bits:

        with path.open("rb") as file:

            file.seek(-1, 2)

            last_byte = file.read(1)[0]

        valid_bits = 8 - padding_bits

        if last_byte >> valid_bits:

            raise RuntimeError(
                f"{split}: Non-zero unused padding bits."
            )

    # --------------------------------------------------------
    # SHA-256
    # --------------------------------------------------------

    logger.info(
        "%s: Calculating SHA-256...",
        split.upper(),
    )

    actual_sha = calculate_sha256(path)

    expected_sha = info["sha256"]

    if actual_sha != expected_sha:

        raise RuntimeError(
            f"{split}: SHA-256 mismatch."
        )

    elapsed = time.perf_counter() - start_time

    result = {
        "split": split,
        "verified": True,
        "tokens": tokens_scanned,
        "eos_count": actual_eos,
        "documents": expected_documents,
        "minimum_token_id": minimum_id,
        "maximum_token_id": maximum_id,
        "file_bytes": actual_bytes,
        "sha256_matches": True,
        "padding_bits_valid": True,
        "elapsed_seconds": round(elapsed, 2),
    }

    logger.info(
        "%s VERIFIED | tokens=%s | EOS=%s | time=%.2fs",
        split.upper(),
        f"{tokens_scanned:,}",
        f"{actual_eos:,}",
        elapsed,
    )

    return result


# ============================================================
# Main
# ============================================================

def main() -> None:

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        manifest = json.load(file)

    if manifest["storage"]["bit_width"] != BIT_WIDTH:
        raise RuntimeError("Unexpected bit width.")

    if manifest["tokenizer"]["eos_id"] != EOS_ID:
        raise RuntimeError("Unexpected EOS ID.")

    logger.info("=" * 65)
    logger.info("JAMSHID TOKENIZED DATA VERIFICATION")
    logger.info("=" * 65)

    results = {}

    for split in (
        "train",
        "validation",
        "test",
    ):

        results[split] = verify_split(
            split,
            manifest["splits"][split],
        )

    total_tokens = sum(
        item["tokens"]
        for item in results.values()
    )

    total_eos = sum(
        item["eos_count"]
        for item in results.values()
    )

    total_documents = sum(
        item["documents"]
        for item in results.values()
    )

    if total_tokens != manifest["totals"]["tokens"]:
        raise RuntimeError("Global token count mismatch.")

    if total_eos != manifest["totals"]["eos_tokens"]:
        raise RuntimeError("Global EOS count mismatch.")

    if total_documents != manifest["totals"]["documents"]:
        raise RuntimeError("Global document count mismatch.")

    report = {
        "verified": True,
        "format": manifest["format"],
        "splits": results,
        "totals": {
            "tokens": total_tokens,
            "eos": total_eos,
            "documents": total_documents,
        },
    }

    report_path = DATA_DIR / "verification_report.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("=" * 65)
    logger.info("ALL FILES VERIFIED SUCCESSFULLY")
    logger.info("Total tokens: %s", f"{total_tokens:,}")
    logger.info("Total EOS: %s", f"{total_eos:,}")
    logger.info("Total documents: %s", f"{total_documents:,}")
    logger.info("Report: %s", report_path)
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
