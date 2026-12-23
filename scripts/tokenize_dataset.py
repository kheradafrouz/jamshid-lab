"""Tokenize Parquet documents and build a Jamshid U13 dataset.

Pipeline
--------
1. Discover train_*.parquet and test_*.parquet.
2. Read documents in streaming batches.
3. Remove exact duplicates using SQLite.
4. Remove train/test contamination by processing train first.
5. Create a deterministic validation split from train.
6. Tokenize documents using HekmatTokenizerAdapter.
7. Append EOS to every document.
8. Write 13-bit LSB-first U13 streams.
9. Generate manifest.json and verification_report.json.

Expected input
--------------
input_dir/
    train_00000.parquet
    train_00001.parquet
    train_00002.parquet
    test_00000.parquet

Expected Parquet schema
-----------------------
text: string

Output
------
output_dir/
    train.u13
    validation.u13
    test.u13
    manifest.json
    verification_report.json

Example
-------
python scripts/tokenize_dataset.py ^
    --input-dir "E:/Project/Jamshid/dataset/pre-training" ^
    --tokenizer-dir "E:/Project/Jamshid/laboratory/tokenizer/v0.1/models/Jamshid_v0.0.2_8k" ^
    --output-dir "data/tokenized/jamshid_v0.0.2_8k" ^
    --context-length 512 ^
    --validation-fraction 0.05 ^
    --batch-size 256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time

from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


try:
    from src.tokenization import load_tokenizer
    from src.data.u13_writer import (
        U13Writer,
        FORMAT_ID,
        BIT_WIDTH,
    )

except ImportError as exc:
    raise ImportError(
        "Could not import Jamshid project modules. "
        "Make sure this script is located inside the project's "
        "'scripts' directory and that the project structure is valid."
    ) from exc


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_TEXT_COLUMN = "text"
DEFAULT_BATCH_SIZE = 256
DEFAULT_CONTEXT_LENGTH = 512
DEFAULT_VALIDATION_FRACTION = 0.05

DEFAULT_SEED = "jamshid-dataset-v1"

DEFAULT_VOCAB_SIZE = 8192

TRAIN_PATTERN = "train_*.parquet"
TEST_PATTERN = "test_*.parquet"

MANIFEST_FILENAME = "manifest.json"
VERIFICATION_FILENAME = "verification_report.json"

SPLIT_NAMES = ("train", "validation", "test")


# ---------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------

class DatasetPreparationError(Exception):
    """Base exception for dataset preparation failures."""


class DatasetSchemaError(DatasetPreparationError):
    """Raised when a Parquet file has an invalid schema."""


class DatasetIntegrityError(DatasetPreparationError):
    """Raised when generated dataset integrity checks fail."""


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def utc_now() -> str:
    """Return the current UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> bytes:
    """Calculate a document's SHA-256 digest."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).digest()


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 digest of a file using streaming reads."""

    hasher = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


def non_overlapping_blocks(
    token_count: int,
    context_length: int,
) -> int:
    """Calculate the number of complete non-overlapping LM windows."""

    sample_length = context_length + 1

    return max(
        0,
        (token_count - sample_length) // context_length + 1,
    )


def discover_parquet_files(
    input_dir: Path,
    pattern: str,
) -> list[Path]:
    """Discover Parquet files using a deterministic ordering."""

    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file()
    )


# ---------------------------------------------------------------------
# Deterministic split
# ---------------------------------------------------------------------

def belongs_to_validation(
    document_digest: bytes,
    seed: str,
    validation_fraction: float,
) -> bool:
    """Determine whether a document belongs to validation.

    The decision is deterministic and independent of file order.

    The same document and seed always produce the same result.
    """

    if validation_fraction <= 0:
        return False

    if validation_fraction >= 1:
        return True

    seed_bytes = seed.encode("utf-8")

    split_digest = hashlib.sha256(
        seed_bytes + b":" + document_digest
    ).digest()

    value = int.from_bytes(
        split_digest[:8],
        byteorder="big",
        signed=False,
    )

    threshold = int(
        validation_fraction * (1 << 64)
    )

    return value < threshold


# ---------------------------------------------------------------------
# SQLite deduplication
# ---------------------------------------------------------------------

def create_dedup_database(
    database_path: Path,
) -> sqlite3.Connection:
    """Create a disk-backed exact-deduplication database."""

    connection = sqlite3.connect(database_path)

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            digest BLOB PRIMARY KEY
        ) WITHOUT ROWID
        """
    )

    # Balance durability and throughput for a temporary database.
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA temp_store = FILE")
    connection.execute("PRAGMA cache_size = -32768")

    connection.commit()

    return connection


def register_document(
    connection: sqlite3.Connection,
    digest: bytes,
) -> bool:
    """Register a document digest.

    Returns True if the document is new, otherwise False.
    """

    cursor = connection.execute(
        """
        INSERT OR IGNORE INTO documents (digest)
        VALUES (?)
        """,
        (digest,),
    )

    return cursor.rowcount == 1


# ---------------------------------------------------------------------
# Parquet streaming
# ---------------------------------------------------------------------

def iter_parquet_batches(
    parquet_path: Path,
    text_column: str,
    batch_size: int,
) -> Iterator[list[str]]:
    """Read a Parquet file as batches of text documents."""

    try:
        import pyarrow.parquet as pq

    except ImportError as exc:
        raise DatasetPreparationError(
            "PyArrow is required. Install it using: pip install pyarrow"
        ) from exc

    parquet_file = pq.ParquetFile(parquet_path)

    if text_column not in parquet_file.schema_arrow.names:

        raise DatasetSchemaError(
            f"Column '{text_column}' was not found in "
            f"{parquet_path.name}. "
            f"Available columns: {parquet_file.schema_arrow.names}"
        )

    for record_batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=[text_column],
    ):

        column_index = record_batch.schema.get_field_index(
            text_column
        )

        values = record_batch.column(column_index).to_pylist()

        yield values


# ---------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------

def load_and_validate_tokenizer(
    tokenizer_dir: Path,
) -> tuple[Any, int, int]:
    """Load HekmatTokenizer and validate its metadata."""

    if not tokenizer_dir.exists():
        raise FileNotFoundError(
            f"Tokenizer directory does not exist: {tokenizer_dir}"
        )

    tokenizer = load_tokenizer(tokenizer_dir)

    vocab_size = int(tokenizer.vocab_size)
    eos_id = int(tokenizer.eos_id)

    if vocab_size != DEFAULT_VOCAB_SIZE:

        raise DatasetIntegrityError(
            f"U13 currently expects vocabulary size "
            f"{DEFAULT_VOCAB_SIZE}, but tokenizer reports {vocab_size}."
        )

    if not 0 <= eos_id < vocab_size:

        raise DatasetIntegrityError(
            f"Invalid tokenizer EOS ID: {eos_id}"
        )

    if vocab_size > (1 << BIT_WIDTH):

        raise DatasetIntegrityError(
            f"Tokenizer vocabulary does not fit in {BIT_WIDTH} bits."
        )

    return tokenizer, vocab_size, eos_id


def tokenize_batch(
    tokenizer: Any,
    documents: list[str],
    eos_id: int,
) -> list[list[int]]:
    """Tokenize a batch and validate its output."""

    if not documents:
        return []

    token_batches = tokenizer.encode_batch(documents)

    if len(token_batches) != len(documents):

        raise DatasetIntegrityError(
            "Tokenizer returned a different number of documents "
            "than the input batch."
        )

    normalized_batches: list[list[int]] = []

    for document_tokens in token_batches:

        tokens = [int(token) for token in document_tokens]

        # Ensure exactly one EOS is appended by write_document().
        # Remove existing trailing EOS tokens if the tokenizer
        # itself includes them.
        while tokens and tokens[-1] == eos_id:
            tokens.pop()

        normalized_batches.append(tokens)

    return normalized_batches


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def empty_split_statistics() -> dict[str, int]:
    return {
        "documents": 0,
        "total_tokens": 0,
    }


def update_split_statistics(
    statistics: dict[str, int],
    token_count: int,
) -> None:

    statistics["documents"] += 1
    statistics["total_tokens"] += token_count


# ---------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------

def process_parquet_files(
    *,
    files: list[Path],
    split_name: str,
    tokenizer: Any,
    eos_id: int,
    vocab_size: int,
    writer: U13Writer,
    connection: sqlite3.Connection,
    text_column: str,
    batch_size: int,
    validation_fraction: float,
    seed: str,
    statistics: dict[str, int],
    verbose: bool = True,
) -> dict[str, int]:
    """Process Parquet files and write their documents to U13.

    Train files are processed before test files. The same SQLite
    database is shared across all splits, preventing duplicate
    documents from appearing in multiple splits.

    For train documents, deterministic hashing determines whether
    they go to train or validation.

    For test documents, all previously seen documents are skipped.
    """

    counters = {
        "rows_seen": 0,
        "null_documents": 0,
        "empty_documents": 0,
        "duplicate_documents": 0,
        "written_documents": 0,
        "written_tokens": 0,
    }

    for file_index, parquet_path in enumerate(files, start=1):

        if verbose:

            print(
                f"\n[{split_name.upper()}] "
                f"File {file_index}/{len(files)}: "
                f"{parquet_path.name}"
            )

        batch_index = 0

        for raw_documents in iter_parquet_batches(
            parquet_path,
            text_column,
            batch_size,
        ):

            batch_index += 1

            accepted_documents: list[str] = []
            accepted_digests: list[bytes] = []
            target_splits: list[str] = []

            # ---------------------------------------------------------
            # Deduplicate and assign split
            # ---------------------------------------------------------

            for raw_text in raw_documents:

                counters["rows_seen"] += 1

                if raw_text is None:

                    counters["null_documents"] += 1
                    continue

                if not isinstance(raw_text, str):

                    raise DatasetSchemaError(
                        f"Expected strings in '{text_column}', "
                        f"got {type(raw_text).__name__} in "
                        f"{parquet_path.name}."
                    )

                if not raw_text.strip():

                    counters["empty_documents"] += 1
                    continue

                digest = sha256_text(raw_text)

                is_new = register_document(
                    connection,
                    digest,
                )

                if not is_new:

                    counters["duplicate_documents"] += 1
                    continue

                if split_name == "train":

                    if belongs_to_validation(
                        digest,
                        seed,
                        validation_fraction,
                    ):

                        target_split = "validation"

                    else:

                        target_split = "train"

                elif split_name == "test":

                    target_split = "test"

                else:

                    raise ValueError(
                        f"Unsupported split: {split_name}"
                    )

                accepted_documents.append(raw_text)
                accepted_digests.append(digest)
                target_splits.append(target_split)

            # Commit deduplication records periodically.
            connection.commit()

            if not accepted_documents:
                continue

            # ---------------------------------------------------------
            # Tokenization
            # ---------------------------------------------------------

            encoded_documents = tokenize_batch(
                tokenizer,
                accepted_documents,
                eos_id,
            )

            # ---------------------------------------------------------
            # Write documents to their respective U13 streams
            # ---------------------------------------------------------

            for tokens, target_split in zip(
                encoded_documents,
                target_splits,
            ):

                target_writer = writer[target_split]

                # Each document gets exactly one EOS token.
                written_count = target_writer.write_document(
                    tokens,
                    eos_id=eos_id,
                )

                statistics[target_split]["documents"] += 1

                statistics[target_split]["total_tokens"] += (
                    written_count
                )

                counters["written_documents"] += 1
                counters["written_tokens"] += written_count

            if verbose and batch_index % 100 == 0:

                print(
                    f"  Batches: {batch_index:,} | "
                    f"Rows: {counters['rows_seen']:,} | "
                    f"Written documents: "
                    f"{counters['written_documents']:,}"
                )

        if verbose:

            print(
                f"  Completed: {parquet_path.name} | "
                f"Rows: {counters['rows_seen']:,} | "
                f"Duplicates: "
                f"{counters['duplicate_documents']:,} | "
                f"Written: "
                f"{counters['written_documents']:,}"
            )

    connection.commit()

    return counters


# ---------------------------------------------------------------------
# Output verification
# ---------------------------------------------------------------------


def verify_output_file(
    path: Path,
    expected_token_count: int,
    expected_byte_count: int,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify the generated U13 file."""

    if not path.exists():
        raise DatasetIntegrityError(
            f"Generated file does not exist: {path}"
        )

    actual_size = path.stat().st_size

    expected_size = (
        expected_token_count * BIT_WIDTH + 7
    ) // 8

    if actual_size != expected_size:
        raise DatasetIntegrityError(
            f"Invalid file size for {path.name}: "
            f"expected {expected_size}, got {actual_size}."
        )

    if actual_size != expected_byte_count:
        raise DatasetIntegrityError(
            f"Writer byte count mismatch for {path.name}."
        )

    actual_sha256 = sha256_file(path)

    if actual_sha256 != expected_sha256:
        raise DatasetIntegrityError(
            f"SHA-256 mismatch for {path.name}."
        )

    return {
        "verified": True,
        "sha256_matches": True,
        "file_size": actual_size,
        "tokens": expected_token_count,
        "sha256": actual_sha256,
    }

# ---------------------------------------------------------------------
# Metadata generation
# ---------------------------------------------------------------------

def build_manifest(
    *,
    tokenizer_dir: Path,
    vocab_size: int,
    eos_id: int,
    context_length: int,
    seed: str,
    validation_fraction: float,
    statistics: dict[str, dict[str, int]],
    writer_metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:

    splits: dict[str, Any] = {}

    for split_name in SPLIT_NAMES:

        if split_name == "test" and (
            statistics[split_name]["documents"] == 0
        ):
            continue

        total_tokens = statistics[split_name]["total_tokens"]

        writer_info = writer_metadata[split_name]

        splits[split_name] = {
            "file": f"{split_name}.u13",
            "documents": statistics[split_name]["documents"],
            "total_tokens": total_tokens,
            "non_overlapping_blocks": non_overlapping_blocks(
                total_tokens,
                context_length,
            ),
            "context_length": context_length,
            "byte_count": writer_info["byte_count"],
            "sha256": writer_info["sha256"],
        }

    return {
        "format": FORMAT_ID,
        "version": 1,
        "created_at": utc_now(),

        "tokenizer": {
            "name": "HekmatTokenizer",
            "model": tokenizer_dir.name,
            "vocab_size": vocab_size,
            "eos_id": eos_id,
        },

        "storage": {
            "bit_width": BIT_WIDTH,
            "byte_order": "little",
            "bit_order": "lsb_first",
        },

        "context_length": context_length,

        "preprocessing": {
            "deduplication": "exact_sha256",
            "deduplication_scope": "global_across_all_splits",
            "validation_fraction": validation_fraction,
            "validation_seed": seed,
            "validation_strategy": "deterministic_hash",
            "test_strategy": "preserve_test_remove_train_overlap",
            "eos_appended_per_document": True,
        },

        "splits": splits,
    }


def build_verification_report(
    manifest: dict[str, Any],
    verification_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:

    return {
        "format": FORMAT_ID,
        "verified": all(
            item["verified"]
            and item["sha256_matches"]
            for item in verification_results.values()
        ),
        "created_at": utc_now(),
        "splits": verification_results,
    }


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------

def prepare_dataset(args: argparse.Namespace) -> None:
    """Execute the complete tokenization pipeline."""

    start_time = time.perf_counter()

    input_dir = args.input_dir.resolve()
    tokenizer_dir = args.tokenizer_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():

        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    if not input_dir.is_dir():

        raise NotADirectoryError(
            f"Input path is not a directory: {input_dir}"
        )

    if args.context_length <= 0:

        raise ValueError(
            "context_length must be greater than zero."
        )

    if args.batch_size <= 0:

        raise ValueError(
            "batch_size must be greater than zero."
        )

    if not 0 <= args.validation_fraction < 1:

        raise ValueError(
            "validation_fraction must be in [0, 1)."
        )

    # -------------------------------------------------------------
    # Discover input files
    # -------------------------------------------------------------

    train_files = discover_parquet_files(
        input_dir,
        TRAIN_PATTERN,
    )

    test_files = discover_parquet_files(
        input_dir,
        TEST_PATTERN,
    )

    if not train_files:

        raise DatasetPreparationError(
            f"No files matching '{TRAIN_PATTERN}' were found "
            f"in {input_dir}."
        )

    print("=" * 72)
    print("JAMSHID DATASET TOKENIZATION")
    print("=" * 72)

    print(f"Input directory : {input_dir}")
    print(f"Tokenizer       : {tokenizer_dir}")
    print(f"Output directory: {output_dir}")

    print(f"\nTrain files: {len(train_files)}")

    for path in train_files:
        print(f"  - {path.name}")

    print(f"\nTest files: {len(test_files)}")

    for path in test_files:
        print(f"  - {path.name}")

    # -------------------------------------------------------------
    # Load tokenizer
    # -------------------------------------------------------------

    print("\nLoading HekmatTokenizer...")

    tokenizer, vocab_size, eos_id = (
        load_and_validate_tokenizer(tokenizer_dir)
    )

    print(f"Vocabulary size: {vocab_size}")
    print(f"EOS token ID   : {eos_id}")

    # -------------------------------------------------------------
    # Prepare output directory
    # -------------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Refuse to overwrite an existing dataset unless requested.
    existing_outputs = [
        output_dir / "train.u13",
        output_dir / "validation.u13",
        output_dir / "test.u13",
        output_dir / MANIFEST_FILENAME,
        output_dir / VERIFICATION_FILENAME,
    ]

    if not args.overwrite:

        existing = [
            path for path in existing_outputs if path.exists()
        ]

        if existing:

            raise FileExistsError(
                "Output files already exist. Use --overwrite to "
                "replace them:\n"
                + "\n".join(str(path) for path in existing)
            )

    # -------------------------------------------------------------
    # Initialize statistics
    # -------------------------------------------------------------

    statistics = {
        split_name: empty_split_statistics()
        for split_name in SPLIT_NAMES
    }

    writer_metadata: dict[str, dict[str, Any]] = {}

    # -------------------------------------------------------------
    # Streaming processing
    # -------------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="jamshid_dedup_"
    ) as temporary_dir:

        database_path = Path(temporary_dir) / "dedup.sqlite3"

        connection = create_dedup_database(database_path)

        try:

            with ExitStack() as stack:

                writers: dict[str, U13Writer] = {}

                # Train and validation are always created.
                writers["train"] = stack.enter_context(
                    U13Writer(
                        output_dir / "train.u13",
                        vocab_size=vocab_size,
                        overwrite=True,
                        atomic=True,
                    )
                )

                writers["validation"] = stack.enter_context(
                    U13Writer(
                        output_dir / "validation.u13",
                        vocab_size=vocab_size,
                        overwrite=True,
                        atomic=True,
                    )
                )

                # Test is optional.
                if test_files:

                    writers["test"] = stack.enter_context(
                        U13Writer(
                            output_dir / "test.u13",
                            vocab_size=vocab_size,
                            overwrite=True,
                            atomic=True,
                        )
                    )

                print("\nStarting train processing...")

                train_counters = process_parquet_files(
                    files=train_files,
                    split_name="train",
                    tokenizer=tokenizer,
                    eos_id=eos_id,
                    vocab_size=vocab_size,
                    writer=writers,
                    connection=connection,
                    text_column=args.text_column,
                    batch_size=args.batch_size,
                    validation_fraction=args.validation_fraction,
                    seed=args.seed,
                    statistics=statistics,
                )

                print("\nTrain processing completed.")

                if test_files:

                    print("\nStarting test processing...")

                    test_counters = process_parquet_files(
                        files=test_files,
                        split_name="test",
                        tokenizer=tokenizer,
                        eos_id=eos_id,
                        vocab_size=vocab_size,
                        writer=writers,
                        connection=connection,
                        text_column=args.text_column,
                        batch_size=args.batch_size,
                        validation_fraction=args.validation_fraction,
                        seed=args.seed,
                        statistics=statistics,
                    )

                    print("\nTest processing completed.")

                else:

                    test_counters = {
                        "rows_seen": 0,
                        "null_documents": 0,
                        "empty_documents": 0,
                        "duplicate_documents": 0,
                        "written_documents": 0,
                        "written_tokens": 0,
                    }

            # ExitStack has now finalized all writers successfully.
            # Collect metadata after finalization.

            for split_name, writer in writers.items():

                writer_metadata[split_name] = writer.metadata()

        finally:

            connection.close()

    # -------------------------------------------------------------
    # Verify generated files
    # -------------------------------------------------------------

    print("\nVerifying generated U13 files...")

    verification_results: dict[str, dict[str, Any]] = {}

    for split_name, writer_info in writer_metadata.items():

        path = output_dir / f"{split_name}.u13"

        verification_results[split_name] = verify_output_file(
            path=path,
            expected_token_count=statistics[split_name]["total_tokens"],
            expected_byte_count=writer_info["byte_count"],
            expected_sha256=writer_info["sha256"],
        )

        print(f"  [OK] {path.name}")

    # -------------------------------------------------------------
    # Generate manifest
    # -------------------------------------------------------------

    manifest = build_manifest(
        tokenizer_dir=tokenizer_dir,
        vocab_size=vocab_size,
        eos_id=eos_id,
        context_length=args.context_length,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        statistics=statistics,
        writer_metadata=writer_metadata,
    )

    report = build_verification_report(
        manifest,
        verification_results,
    )

    if not report["verified"]:

        raise DatasetIntegrityError(
            "Dataset verification did not pass."
        )

    write_json_atomic(
        output_dir / MANIFEST_FILENAME,
        manifest,
    )

    write_json_atomic(
        output_dir / VERIFICATION_FILENAME,
        report,
    )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 72)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 72)

    print(f"\nOutput directory: {output_dir}")

    print("\nSplit statistics:")

    for split_name in SPLIT_NAMES:

        if split_name not in writer_metadata:
            continue

        split_stats = statistics[split_name]

        print(f"\n{split_name.upper()}")

        print(
            f"  Documents : "
            f"{split_stats['documents']:,}"
        )

        print(
            f"  Tokens    : "
            f"{split_stats['total_tokens']:,}"
        )

        print(
            f"  Bytes     : "
            f"{writer_metadata[split_name]['byte_count']:,}"
        )

        print(
            f"  Blocks    : "
            f"{non_overlapping_blocks(
                split_stats['total_tokens'],
                args.context_length
            ):,}"
        )

    print("\nProcessing statistics:")

    print(
        f"  Train rows seen: "
        f"{train_counters['rows_seen']:,}"
    )

    print(
        f"  Train duplicates: "
        f"{train_counters['duplicate_documents']:,}"
    )

    print(
        f"  Test rows seen: "
        f"{test_counters['rows_seen']:,}"
    )

    print(
        f"  Test duplicates / overlaps: "
        f"{test_counters['duplicate_documents']:,}"
    )

    print(f"\nElapsed time: {elapsed:.2f} seconds")

    print("\nGenerated files:")

    for filename in (
        "train.u13",
        "validation.u13",
        "test.u13",
        MANIFEST_FILENAME,
        VERIFICATION_FILENAME,
    ):

        path = output_dir / filename

        if path.exists():

            print(
                f"  {filename:<28} "
                f"{path.stat().st_size:,} bytes"
            )

    print("\nVerification: PASSED")
    print("=" * 72)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Build Jamshid U13 tokenized datasets "
            "from Parquet files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing train_*.parquet and test_*.parquet.",
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        required=True,
        help="Directory containing hekmat.htok or tokenizer.json.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for U13 files and metadata.",
    )

    parser.add_argument(
        "--text-column",
        type=str,
        default=DEFAULT_TEXT_COLUMN,
        help="Parquet column containing document text.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of Parquet rows processed per batch.",
    )

    parser.add_argument(
        "--context-length",
        type=int,
        default=DEFAULT_CONTEXT_LENGTH,
        help="Model context length recorded in the manifest.",
    )

    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
        help="Fraction of unique train documents assigned to validation.",
    )

    parser.add_argument(
        "--seed",
        type=str,
        default=DEFAULT_SEED,
        help="Seed used for deterministic train/validation assignment.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing output files.",
    )

    return parser


def main() -> None:

    parser = build_argument_parser()

    args = parser.parse_args()

    try:

        prepare_dataset(args)

    except KeyboardInterrupt:

        print(
            "\nInterrupted by user.",
            file=sys.stderr,
        )

        raise SystemExit(130)

    except Exception as exc:

        print(
            f"\nERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()
