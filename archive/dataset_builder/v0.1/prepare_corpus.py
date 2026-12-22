from __future__ import annotations

import hashlib
import json
import logging
import time

from pathlib import Path
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# Configuration
# ============================================================

ROOT = Path(r"E:\Project\Jamshid\dataset\pre-training")

TRAIN_FILES = [
    ROOT / "train_00000.parquet",
    ROOT / "train_00001.parquet",
    ROOT / "train_00002.parquet",
]

TEST_FILE = ROOT / "test_00000.parquet"

OUTPUT_DIR = ROOT / "prepared_v1"

OUTPUT_FILES = {
    "train": OUTPUT_DIR / "train.parquet",
    "validation": OUTPUT_DIR / "validation.parquet",
    "test": OUTPUT_DIR / "test.parquet",
}

MANIFEST_PATH = OUTPUT_DIR / "manifest.json"
LOG_PATH = OUTPUT_DIR / "prepare_corpus.log"

BATCH_SIZE = 16_384
WRITE_BATCH_SIZE = 8_192

VALIDATION_PERCENT = 1

# Only read this column, even if the source Parquet has
# additional metadata columns.
TEXT_COLUMN = "text"


# ============================================================
# Logging
# ============================================================

def setup_logging() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                LOG_PATH,
                encoding="utf-8",
            ),
        ],
        force=True,
    )


# ============================================================
# Text normalization for hashing
# ============================================================

def normalize_for_hash(text: str) -> str:
    """
    Collapse all whitespace and trim outer whitespace.

    Unicode characters are otherwise unchanged.
    This matches the exact-deduplication policy
    used in the initial audit.
    """
    return " ".join(text.split())


def calculate_hash(text: str) -> bytes:

    normalized = normalize_for_hash(text)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).digest()


def belongs_to_validation(digest: bytes) -> bool:
    """
    Deterministic split.

    The same text always goes to the same split,
    regardless of processing order or execution.
    """
    value = int.from_bytes(digest[:8], "big")

    return value % 100 < VALIDATION_PERCENT


# ============================================================
# Parquet output
# ============================================================

OUTPUT_SCHEMA = pa.schema([
    pa.field("text", pa.string()),
])


def write_buffer(
    split: str,
    writers: dict,
    buffers: dict,
    output_counts: Counter,
) -> None:

    texts = buffers[split]

    if not texts:
        return

    array = pa.array(
        texts,
        type=pa.string(),
    )

    table = pa.Table.from_arrays(
        [array],
        schema=OUTPUT_SCHEMA,
    )

    writers[split].write_table(
        table,
        row_group_size=len(texts),
    )

    output_counts[split] += len(texts)

    texts.clear()


def append_text(
    split: str,
    text: str,
    writers: dict,
    buffers: dict,
    output_counts: Counter,
) -> None:

    buffers[split].append(text)

    if len(buffers[split]) >= WRITE_BATCH_SIZE:
        write_buffer(
            split,
            writers,
            buffers,
            output_counts,
        )


# ============================================================
# Parquet input
# ============================================================

def validate_input_file(path: Path) -> int:

    if not path.exists():
        raise FileNotFoundError(path)

    parquet = pq.ParquetFile(path)

    fields = parquet.schema_arrow.names

    if TEXT_COLUMN not in fields:
        raise RuntimeError(
            f"Missing '{TEXT_COLUMN}' column in {path.name}. "
            f"Available fields: {fields}"
        )

    return parquet.metadata.num_rows


def iter_text_batches(path: Path):

    parquet = pq.ParquetFile(path)

    # Read text only.
    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[TEXT_COLUMN],
    ):
        yield batch.column(0).to_pylist()


# ============================================================
# Main
# ============================================================

def main() -> None:

    start_time = time.perf_counter()

    setup_logging()

    logger = logging.getLogger("prepare_corpus")

    logger.info("=" * 70)
    logger.info("JAMSHID CORPUS PREPARATION")
    logger.info("=" * 70)

    # --------------------------------------------------------
    # Validate files
    # --------------------------------------------------------

    for path in TRAIN_FILES:
        rows = validate_input_file(path)
        logger.info(
            "TRAIN INPUT: %s | rows=%s",
            path.name,
            f"{rows:,}",
        )

    test_rows_expected = validate_input_file(TEST_FILE)

    logger.info(
        "TEST INPUT: %s | rows=%s",
        TEST_FILE.name,
        f"{test_rows_expected:,}",
    )

    # --------------------------------------------------------
    # Prevent accidental overwrite
    # --------------------------------------------------------

    existing_outputs = [
        path
        for path in OUTPUT_FILES.values()
        if path.exists()
    ]

    if MANIFEST_PATH.exists():
        existing_outputs.append(MANIFEST_PATH)

    if existing_outputs:
        raise FileExistsError(
            "Output files already exist. "
            "Remove or rename prepared_v1 before running again:\n"
            + "\n".join(str(path) for path in existing_outputs)
        )

    # --------------------------------------------------------
    # Writers and buffers
    # --------------------------------------------------------

    writers = {
        split: pq.ParquetWriter(
            path,
            OUTPUT_SCHEMA,
            compression="zstd",
            use_dictionary=False,
            write_statistics=True,
        )
        for split, path in OUTPUT_FILES.items()
    }

    buffers = {
        "train": [],
        "validation": [],
        "test": [],
    }

    output_counts = Counter()

    # --------------------------------------------------------
    # Hash indexes
    # --------------------------------------------------------

    # Holds all unique training document hashes.
    train_hashes: set[bytes] = set()

    # Holds unique test-only document hashes.
    test_hashes: set[bytes] = set()

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    stats = {
        "train": {
            "rows_scanned": 0,
            "null_rows": 0,
            "empty_rows": 0,
            "exact_duplicates_removed": 0,
            "unique_rows": 0,
        },

        "test": {
            "rows_scanned": 0,
            "null_rows": 0,
            "empty_rows": 0,
            "matches_to_train_removed": 0,
            "duplicates_within_test_removed": 0,
            "unique_test_only_rows": 0,
        },
    }

    try:

        # ====================================================
        # PHASE 1: Process TRAIN
        # ====================================================

        logger.info("-" * 70)
        logger.info("PHASE 1: TRAIN DEDUPLICATION")
        logger.info("-" * 70)

        for file_index, path in enumerate(TRAIN_FILES, start=1):

            file_start_rows = stats["train"]["rows_scanned"]

            logger.info(
                "Processing train file %d/%d: %s",
                file_index,
                len(TRAIN_FILES),
                path.name,
            )

            for batch_index, texts in enumerate(
                iter_text_batches(path),
                start=1,
            ):

                for raw_text in texts:

                    stats["train"]["rows_scanned"] += 1

                    if raw_text is None:
                        stats["train"]["null_rows"] += 1
                        continue

                    if not isinstance(raw_text, str):
                        raw_text = str(raw_text)

                    text = raw_text.strip()

                    if not text:
                        stats["train"]["empty_rows"] += 1
                        continue

                    digest = calculate_hash(text)

                    # Duplicate within or across train files.
                    if digest in train_hashes:
                        stats["train"]["exact_duplicates_removed"] += 1
                        continue

                    train_hashes.add(digest)

                    stats["train"]["unique_rows"] += 1

                    # Deterministic validation split.
                    if belongs_to_validation(digest):
                        split = "validation"
                    else:
                        split = "train"

                    append_text(
                        split,
                        text,
                        writers,
                        buffers,
                        output_counts,
                    )

                if batch_index % 20 == 0:
                    logger.info(
                        "Train progress: %s rows | unique=%s",
                        f"{stats['train']['rows_scanned']:,}",
                        f"{stats['train']['unique_rows']:,}",
                    )

            file_rows = (
                stats["train"]["rows_scanned"] - file_start_rows
            )

            logger.info(
                "Completed %s | rows=%s",
                path.name,
                f"{file_rows:,}",
            )

        logger.info(
            "TRAIN COMPLETE | rows=%s | unique=%s | duplicates=%s",
            f"{stats['train']['rows_scanned']:,}",
            f"{stats['train']['unique_rows']:,}",
            f"{stats['train']['exact_duplicates_removed']:,}",
        )

        # ====================================================
        # PHASE 2: Process TEST
        # ====================================================

        logger.info("-" * 70)
        logger.info("PHASE 2: TEST LEAKAGE REMOVAL")
        logger.info("-" * 70)

        for batch_index, texts in enumerate(
            iter_text_batches(TEST_FILE),
            start=1,
        ):

            for raw_text in texts:

                stats["test"]["rows_scanned"] += 1

                if raw_text is None:
                    stats["test"]["null_rows"] += 1
                    continue

                if not isinstance(raw_text, str):
                    raw_text = str(raw_text)

                text = raw_text.strip()

                if not text:
                    stats["test"]["empty_rows"] += 1
                    continue

                digest = calculate_hash(text)

                # First check exact overlap with training.
                if digest in train_hashes:
                    stats["test"]["matches_to_train_removed"] += 1
                    continue

                # Then remove internal test duplicates.
                if digest in test_hashes:
                    stats["test"]["duplicates_within_test_removed"] += 1
                    continue

                test_hashes.add(digest)

                stats["test"]["unique_test_only_rows"] += 1

                append_text(
                    "test",
                    text,
                    writers,
                    buffers,
                    output_counts,
                )

            if batch_index % 20 == 0:
                logger.info(
                    "Test progress: %s/%s | retained=%s",
                    f"{stats['test']['rows_scanned']:,}",
                    f"{test_rows_expected:,}",
                    f"{stats['test']['unique_test_only_rows']:,}",
                )

        # ====================================================
        # PHASE 3: Flush remaining records
        # ====================================================

        logger.info("-" * 70)
        logger.info("PHASE 3: FINAL WRITES")
        logger.info("-" * 70)

        for split in buffers:

            write_buffer(
                split,
                writers,
                buffers,
                output_counts,
            )

    finally:

        for writer in writers.values():
            writer.close()

    # ========================================================
    # PHASE 4: Manifest
    # ========================================================

    elapsed = time.perf_counter() - start_time

    manifest = {
        "version": 1,

        "inputs": {
            "train_files": [
                path.name
                for path in TRAIN_FILES
            ],
            "test_file": TEST_FILE.name,
            "text_column": TEXT_COLUMN,
        },

        "deduplication": {
            "algorithm": "SHA-256",
            "normalization": (
                "Unicode unchanged; "
                "whitespace collapsed for hashing"
            ),
            "output_text": (
                "Original text preserved, "
                "outer whitespace stripped"
            ),
        },

        "split": {
            "validation_percent": VALIDATION_PERCENT,
            "method": (
                "int.from_bytes(SHA256(text)[:8], 'big') % 100"
            ),
            "deterministic": True,
        },

        "train": stats["train"],
        "test": stats["test"],

        "outputs": {
            split: {
                "file": path.name,
                "rows": output_counts[split],
            }
            for split, path in OUTPUT_FILES.items()
        },

        "total_output_rows": sum(output_counts.values()),

        "elapsed_seconds": round(elapsed, 2),

        "memory_note": (
            "Unique SHA-256 hashes are held in memory. "
            "No source text is held in memory after its batch."
        ),
    }

    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # ========================================================
    # Final summary
    # ========================================================

    logger.info("=" * 70)
    logger.info("CORPUS PREPARATION COMPLETED")
    logger.info("=" * 70)

    logger.info(
        "Train unique documents: %s",
        f"{stats['train']['unique_rows']:,}",
    )

    logger.info(
        "Train duplicates removed: %s",
        f"{stats['train']['exact_duplicates_removed']:,}",
    )

    logger.info(
        "Train output: %s",
        f"{output_counts['train']:,}",
    )

    logger.info(
        "Validation output: %s",
        f"{output_counts['validation']:,}",
    )

    logger.info(
        "Test -> Train overlap removed: %s",
        f"{stats['test']['matches_to_train_removed']:,}",
    )

    logger.info(
        "Test internal duplicates removed: %s",
        f"{stats['test']['duplicates_within_test_removed']:,}",
    )

    logger.info(
        "Test output: %s",
        f"{output_counts['test']:,}",
    )

    logger.info(
        "Total output rows: %s",
        f"{sum(output_counts.values()):,}",
    )

    logger.info("Elapsed: %.2f seconds", elapsed)
    logger.info("Output directory: %s", OUTPUT_DIR)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
