
from __future__ import annotations

import hashlib
import json
import logging
import os
import time

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hekmat_tokenizer import HekmatTokenizer


# ============================================================
# Configuration
# ============================================================

ROOT = Path(r"E:\Project\Jamshid\dataset\pre-training")

PREPARED_DIR = ROOT / "prepared_v1"

TOKENIZER_PATH = Path(
    r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\models"
    r"\Jamshid_v0.0.2_8k\hekmat.htok"
)

OUTPUT_DIR = ROOT / "tokenized_v1"

PROGRESS_PATH = OUTPUT_DIR / "progress.json"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"
LOG_PATH = OUTPUT_DIR / "tokenize.log"

INPUT_FILES = {
    "train": PREPARED_DIR / "train.parquet",
    "validation": PREPARED_DIR / "validation.parquet",
    "test": PREPARED_DIR / "test.parquet",
}

OUTPUT_FILES = {
    "train": OUTPUT_DIR / "train.u13",
    "validation": OUTPUT_DIR / "validation.u13",
    "test": OUTPUT_DIR / "test.u13",
}

TEXT_COLUMN = "text"

VOCAB_SIZE = 8192
EOS_ID = 8191

CONTEXT_LENGTH = 512
SAMPLE_TOKEN_LENGTH = CONTEXT_LENGTH + 1

BATCH_SIZE = 1024
TOKENIZER_WORKERS = 4

CHECKPOINT_EVERY_BATCHES = 20

BIT_WIDTH = 13
BIT_MASK = (1 << BIT_WIDTH) - 1

FORMAT_NAME = "jamshid-u13-bitpacked-v1"

# The encoded output is a continuous token stream.
# Every document is terminated by EOS.
# No BOS or PAD tokens are inserted.


# ============================================================
# Logging
# ============================================================

def setup_logging() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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


logger = logging.getLogger("jamshid.tokenization")


# ============================================================
# General helpers
# ============================================================

def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(4 * 1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def save_json_atomic(
    path: Path,
    data: dict,
) -> None:

    temporary = path.with_suffix(
        path.suffix + ".tmp"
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


def load_json(path: Path) -> dict:

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def length_bucket(length: int) -> str:

    if length == 0:
        return "0"

    if length <= 8:
        return "1-8"

    if length <= 32:
        return "9-32"

    if length <= 64:
        return "33-64"

    if length <= 128:
        return "65-128"

    if length <= 256:
        return "129-256"

    if length <= 512:
        return "257-512"

    if length <= 1024:
        return "513-1024"

    if length <= 4096:
        return "1025-4096"

    return "over-4096"


HISTOGRAM_BUCKETS = [
    "0",
    "1-8",
    "9-32",
    "33-64",
    "65-128",
    "129-256",
    "257-512",
    "513-1024",
    "1025-4096",
    "over-4096",
]


# ============================================================
# 13-bit bit packing
# ============================================================

def pack_u13(
    token_ids: np.ndarray,
    pending_value: int = 0,
    pending_bits: int = 0,
) -> tuple[bytes, int, int]:
    """
    Pack token IDs into a continuous 13-bit stream.

    Bit order:
        - Least significant bit first.
        - Little-endian bit packing.
        - Each token occupies exactly 13 bits.

    pending_value and pending_bits preserve the unfinished
    byte between batches and checkpoints.

    Returns:
        packed_bytes
        next_pending_value
        next_pending_bits
    """

    if token_ids.size == 0:
        return (
            b"",
            pending_value,
            pending_bits,
        )

    if token_ids.dtype != np.uint16:
        token_ids = token_ids.astype(
            np.uint16,
            copy=False,
        )

    shifts = np.arange(
        BIT_WIDTH,
        dtype=np.uint16,
    )

    bit_matrix = (
        (token_ids.reshape(-1, 1) >> shifts) & 1
    ).astype(np.uint8)

    bits = bit_matrix.reshape(-1)

    if pending_bits:

        prefix = np.fromiter(
            (
                (pending_value >> index) & 1
                for index in range(pending_bits)
            ),
            dtype=np.uint8,
            count=pending_bits,
        )

        bits = np.concatenate(
            (prefix, bits)
        )

    complete_bit_count = (
        bits.size // 8
    ) * 8

    packed = np.packbits(
        bits[:complete_bit_count],
        bitorder="little",
    )

    remainder = bits[complete_bit_count:]

    next_pending_value = 0

    for index, bit in enumerate(remainder):

        next_pending_value |= (
            int(bit) << index
        )

    return (
        packed.tobytes(),
        next_pending_value,
        int(remainder.size),
    )


# ============================================================
# 13-bit unpacking
# ============================================================

def unpack_u13_bytes(
    raw: bytes,
    bit_offset: int,
    count: int,
) -> np.ndarray:
    """
    Decode a sequence of 13-bit token IDs.

    raw:
        Byte sequence beginning at the byte containing
        the first requested token.

    bit_offset:
        Starting bit offset inside the first byte.

    count:
        Number of token IDs to decode.
    """

    if count == 0:
        return np.empty(
            0,
            dtype=np.uint16,
        )

    data = np.frombuffer(
        raw,
        dtype=np.uint8,
    ).astype(np.uint32)

    # Two extra bytes make the final 3-byte read safe.
    data = np.pad(
        data,
        (0, 2),
        mode="constant",
    )

    bit_positions = (
        bit_offset
        + np.arange(
            count,
            dtype=np.uint64,
        ) * BIT_WIDTH
    )

    byte_indices = (
        bit_positions >> 3
    ).astype(np.int64)

    shifts = (
        bit_positions & 7
    ).astype(np.uint32)

    values = (
        data[byte_indices]
        | (data[byte_indices + 1] << 8)
        | (data[byte_indices + 2] << 16)
    )

    return (
        (values >> shifts) & BIT_MASK
    ).astype(np.uint16)


def read_u13_slice(
    path: Path,
    start_token: int,
    count: int,
) -> np.ndarray:
    """
    Read an arbitrary token range from a .u13 file.

    This function is useful for the future PyTorch Dataset.

    Example:
        tokens = read_u13_slice(path, 0, 513)
    """

    if start_token < 0:
        raise ValueError("start_token cannot be negative.")

    if count < 0:
        raise ValueError("count cannot be negative.")

    if count == 0:
        return np.empty(
            0,
            dtype=np.uint16,
        )

    starting_bit = start_token * BIT_WIDTH

    byte_start, bit_offset = divmod(
        starting_bit,
        8,
    )

    byte_count = (
        bit_offset + count * BIT_WIDTH + 7
    ) // 8

    with path.open("rb") as file:

        file.seek(byte_start)

        raw = file.read(byte_count)

    if len(raw) != byte_count:

        raise IOError(
            "Could not read the requested token range."
        )

    return unpack_u13_bytes(
        raw,
        bit_offset,
        count,
    )


def test_bitpacking() -> None:
    """
    Verify packing and unpacking before processing the corpus.
    """

    original = np.array(
        [
            0,
            1,
            2,
            7,
            8,
            31,
            63,
            64,
            127,
            128,
            255,
            256,
            1024,
            2048,
            4095,
            4096,
            8190,
            8191,
        ],
        dtype=np.uint16,
    )

    packed, pending_value, pending_bits = pack_u13(
        original
    )

    raw = packed

    if pending_bits:
        raw += bytes([pending_value])

    restored = unpack_u13_bytes(
        raw,
        bit_offset=0,
        count=len(original),
    )

    if not np.array_equal(
        original,
        restored,
    ):
        raise RuntimeError(
            "13-bit packing self-test failed."
        )

    logger.info(
        "13-bit packing self-test passed."
    )


# ============================================================
# Tokenizer loading and validation
# ============================================================

def load_tokenizer() -> tuple:

    if not TOKENIZER_PATH.exists():

        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    logger.info(
        "Loading tokenizer: %s",
        TOKENIZER_PATH,
    )

    tokenizer = HekmatTokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    vocab_size = tokenizer.get_vocab_size()

    if vocab_size != VOCAB_SIZE:

        raise RuntimeError(
            f"Vocabulary mismatch. "
            f"Expected={VOCAB_SIZE}, actual={vocab_size}"
        )

    if not 0 <= EOS_ID < vocab_size:

        raise RuntimeError(
            f"Invalid EOS ID: {EOS_ID}"
        )

    reported_eos = getattr(
        tokenizer,
        "eos_token_id",
        None,
    )

    if reported_eos is not None:

        if int(reported_eos) != EOS_ID:

            raise RuntimeError(
                f"Tokenizer EOS mismatch. "
                f"Expected={EOS_ID}, actual={reported_eos}"
            )

    eos_representation = tokenizer.id_to_token(
        EOS_ID
    )

    if eos_representation is None:

        raise RuntimeError(
            "EOS token does not exist in the tokenizer vocabulary."
        )

    # Smoke test: ensure encode and decode work.
    probe = "سلام دنیا. Hello world!"

    probe_ids = tokenizer.encode(
        probe,
        allow_special=False,
    )

    if not isinstance(probe_ids, (list, tuple)):

        raise RuntimeError(
            "Unexpected tokenizer.encode() output."
        )

    for token_id in probe_ids:

        token_id = int(token_id)

        if not 0 <= token_id < VOCAB_SIZE:

            raise RuntimeError(
                f"Invalid token ID in smoke test: {token_id}"
            )

        if token_id == EOS_ID:

            raise RuntimeError(
                "EOS appeared inside encode() output. "
                "Check allow_special=False."
            )

    decoded = tokenizer.decode(probe_ids)

    if not isinstance(decoded, str):

        raise RuntimeError(
            "Tokenizer decode smoke test failed."
        )

    logger.info("Tokenizer loaded successfully.")
    logger.info("Vocabulary size: %s", vocab_size)
    logger.info("EOS ID: %s", EOS_ID)
    logger.info("EOS token representation: %r", eos_representation)
    logger.info(
        "Tokenizer normalization: %s",
        getattr(tokenizer, "normalization", None),
    )
    logger.info(
        "Tokenizer pretokenizer: %s",
        getattr(tokenizer, "pretokenizer", None),
    )

    return (
        tokenizer,
        str(eos_representation),
    )


# ============================================================
# Prepared dataset validation
# ============================================================

def validate_prepared_inputs() -> tuple[dict, str]:

    prepared_manifest_path = (
        PREPARED_DIR / "manifest.json"
    )

    if not prepared_manifest_path.exists():

        raise FileNotFoundError(
            "prepared_v1/manifest.json not found."
        )

    prepared_manifest = load_json(
        prepared_manifest_path
    )

    if not PREPARED_DIR.exists():

        raise FileNotFoundError(PREPARED_DIR)

    input_info = {}

    for split, path in INPUT_FILES.items():

        if not path.exists():

            raise FileNotFoundError(path)

        parquet = pq.ParquetFile(path)

        fields = parquet.schema_arrow.names

        if TEXT_COLUMN not in fields:

            raise RuntimeError(
                f"Missing '{TEXT_COLUMN}' column in {path.name}. "
                f"Available fields: {fields}"
            )

        field_type = parquet.schema_arrow.field(
            TEXT_COLUMN
        ).type

        if not (
            pa.types.is_string(field_type)
            or pa.types.is_large_string(field_type)
        ):

            raise TypeError(
                f"Expected string column, got {field_type} "
                f"in {path.name}"
            )

        actual_rows = parquet.metadata.num_rows

        expected_rows = int(
            prepared_manifest["outputs"][split]["rows"]
        )

        if actual_rows != expected_rows:

            raise RuntimeError(
                f"Input row count mismatch for {split}: "
                f"manifest={expected_rows}, parquet={actual_rows}"
            )

        stat = path.stat()

        input_info[split] = {
            "path": str(path.resolve()),
            "file": path.name,
            "rows": actual_rows,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

        logger.info(
            "Input validated: %s | rows=%s | size=%.2f MiB",
            path.name,
            f"{actual_rows:,}",
            stat.st_size / (1024 * 1024),
        )

    prepared_manifest_hash = sha256_file(
        prepared_manifest_path
    )

    return (
        input_info,
        prepared_manifest_hash,
    )


# ============================================================
# Checkpoint initialization
# ============================================================

def new_split_state() -> dict:

    return {
        "complete": False,

        "rows_processed": 0,

        "documents_encoded": 0,

        "text_tokens": 0,
        "eos_count": 0,
        "tokens_written": 0,

        "null_rows": 0,
        "empty_rows": 0,

        "min_document_tokens": None,
        "max_document_tokens": 0,

        "length_histogram": {
            key: 0
            for key in HISTOGRAM_BUCKETS
        },

        # Bitpacker state for safe resume.
        "pending_value": 0,
        "pending_bits": 0,

        "final_padding_bits": 0,
        "packed_bytes": 0,

        "elapsed_seconds": 0.0,
    }


def create_job_config(
    input_info: dict,
    prepared_manifest_hash: str,
    tokenizer_hash: str,
) -> dict:

    return {
        "format": FORMAT_NAME,

        "tokenizer_path": str(
            TOKENIZER_PATH.resolve()
        ),

        "tokenizer_sha256": tokenizer_hash,

        "prepared_manifest_sha256": prepared_manifest_hash,

        "input_files": input_info,

        "text_column": TEXT_COLUMN,

        "vocab_size": VOCAB_SIZE,
        "eos_id": EOS_ID,

        "context_length": CONTEXT_LENGTH,

        "bit_width": BIT_WIDTH,
        "bit_order": "little; least-significant-bit first",

        "batch_size": BATCH_SIZE,
        "tokenizer_workers": TOKENIZER_WORKERS,

        "allow_special": False,
    }


def initialize_checkpoint(
    job_config: dict,
) -> dict:

    config_bytes = json.dumps(
        job_config,
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    fingerprint = hashlib.sha256(
        config_bytes
    ).hexdigest()

    if PROGRESS_PATH.exists():

        progress = load_json(
            PROGRESS_PATH
        )

        if progress.get("version") != 1:

            raise RuntimeError(
                "Unsupported progress checkpoint version."
            )

        if progress.get("fingerprint") != fingerprint:

            raise RuntimeError(
                "Checkpoint fingerprint mismatch.\n"
                "Tokenizer, input files or configuration changed.\n"
                "Do not reuse this checkpoint with different inputs."
            )

        logger.info(
            "Existing checkpoint found. Resume enabled."
        )

        return progress

    existing_outputs = [
        path
        for path in OUTPUT_FILES.values()
        if path.exists()
    ]

    if MANIFEST_PATH.exists():
        existing_outputs.append(MANIFEST_PATH)

    if existing_outputs:

        raise FileExistsError(
            "Output files exist but progress.json is missing. "
            "Refusing to overwrite them."
        )

    progress = {
        "version": 1,

        "fingerprint": fingerprint,

        "job_config": job_config,

        "splits": {
            split: new_split_state()
            for split in INPUT_FILES
        },
    }

    save_json_atomic(
        PROGRESS_PATH,
        progress,
    )

    logger.info(
        "New checkpoint initialized."
    )

    return progress


# ============================================================
# Resume integrity
# ============================================================

def validate_resume_file(
    path: Path,
    state: dict,
) -> None:

    tokens_written = int(
        state["tokens_written"]
    )

    if state["complete"]:

        expected_bytes = (
            tokens_written * BIT_WIDTH + 7
        ) // 8

        if int(state["pending_bits"]) != 0:

            raise RuntimeError(
                f"Completed split has pending bits: {path.name}"
            )

    else:

        expected_bytes = (
            tokens_written * BIT_WIDTH
        ) // 8

        expected_pending_bits = (
            tokens_written * BIT_WIDTH
        ) % 8

        if int(state["pending_bits"]) != expected_pending_bits:

            raise RuntimeError(
                f"Checkpoint bit alignment mismatch: {path.name}"
            )

        pending_value = int(
            state["pending_value"]
        )

        if pending_value >= (
            1 << expected_pending_bits
            if expected_pending_bits
            else 1
        ):

            raise RuntimeError(
                f"Invalid pending bit state: {path.name}"
            )

    if not path.exists():

        if expected_bytes:

            raise FileNotFoundError(
                f"Checkpoint expects {expected_bytes} bytes "
                f"but file is missing: {path}"
            )

        path.touch()

        return

    actual_bytes = path.stat().st_size

    if actual_bytes < expected_bytes:

        raise IOError(
            f"Output file is shorter than its checkpoint.\n"
            f"File: {path}\n"
            f"Expected: {expected_bytes}\n"
            f"Actual: {actual_bytes}"
        )

    if actual_bytes > expected_bytes:

        logger.warning(
            "Truncating uncommitted output bytes: %s | %s -> %s",
            path.name,
            actual_bytes,
            expected_bytes,
        )

        with path.open("r+b") as file:

            file.truncate(expected_bytes)
            file.flush()
            os.fsync(file.fileno())


# ============================================================
# Convert encoded documents to a flat token array
# ============================================================

def flatten_encodings(
    encodings,
):

    for document_ids in encodings:

        for raw_id in document_ids:

            token_id = int(raw_id)

            if not 0 <= token_id < VOCAB_SIZE:

                raise ValueError(
                    f"Token ID outside vocabulary: {token_id}"
                )

            if token_id == EOS_ID:

                raise ValueError(
                    "EOS ID appeared inside document encoding. "
                    "Only the pipeline is allowed to insert EOS."
                )

            yield token_id

        # Exactly one EOS after each document.
        yield EOS_ID


# ============================================================
# Process one split
# ============================================================

def process_split(
    split: str,
    tokenizer,
    progress: dict,
    expected_rows: int,
) -> None:

    state = progress["splits"][split]

    input_path = INPUT_FILES[split]
    output_path = OUTPUT_FILES[split]

    validate_resume_file(
        output_path,
        state,
    )

    if state["complete"]:

        logger.info(
            "%s already completed. Skipping.",
            split.upper(),
        )

        return

    resume_rows = int(
        state["rows_processed"]
    )

    if resume_rows > expected_rows:

        raise RuntimeError(
            f"Checkpoint rows exceed input rows for {split}."
        )

    logger.info("=" * 70)
    logger.info("STARTING SPLIT: %s", split.upper())
    logger.info("Input: %s", input_path.name)
    logger.info("Rows: %s", f"{expected_rows:,}")
    logger.info("Resume from row: %s", f"{resume_rows:,}")
    logger.info("=" * 70)

    rows_scanned = 0
    batches_since_checkpoint = 0

    run_start = time.perf_counter()

    tokens_at_start = int(
        state["tokens_written"]
    )

    with output_path.open(
        "ab",
        buffering=8 * 1024 * 1024,
    ) as output:

        parquet = pq.ParquetFile(
            input_path
        )

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=[TEXT_COLUMN],
        ):

            values = batch.column(0).to_pylist()

            batch_start = rows_scanned

            rows_scanned += len(values)

            # Skip already checkpointed batches.
            if rows_scanned <= resume_rows:
                continue

            # Handle a partial batch if needed.
            start_index = max(
                0,
                resume_rows - batch_start,
            )

            values = values[start_index:]

            valid_texts = []

            null_count = 0
            empty_count = 0

            for text in values:

                if text is None:

                    null_count += 1
                    continue

                if not isinstance(text, str):

                    raise TypeError(
                        f"Expected str in {input_path.name}, "
                        f"got {type(text).__name__}"
                    )

                if not text.strip():

                    empty_count += 1
                    continue

                # Do not modify the text here.
                # Normalization is already part of the tokenizer.
                valid_texts.append(text)

            state["null_rows"] += null_count
            state["empty_rows"] += empty_count

            if valid_texts:

                encodings = tokenizer.encode_batch(
                    valid_texts,
                    workers=TOKENIZER_WORKERS,
                    allow_special=False,
                )

                if len(encodings) != len(valid_texts):

                    raise RuntimeError(
                        "encode_batch returned an unexpected "
                        "number of encoded documents."
                    )

                document_lengths = [
                    len(ids)
                    for ids in encodings
                ]

                text_token_count = sum(
                    document_lengths
                )

                total_token_count = (
                    text_token_count + len(encodings)
                )

                flat_ids = np.fromiter(
                    flatten_encodings(encodings),
                    dtype=np.uint16,
                    count=total_token_count,
                )

                if flat_ids.size != total_token_count:

                    raise RuntimeError(
                        "Flattened token count mismatch."
                    )

                if flat_ids.size:

                    if int(flat_ids.max()) >= VOCAB_SIZE:

                        raise RuntimeError(
                            "Token ID exceeds vocabulary size."
                        )

                    if int(flat_ids.min()) < 0:

                        raise RuntimeError(
                            "Negative token ID detected."
                        )

                packed_bytes, next_pending_value, next_pending_bits = (
                    pack_u13(
                        flat_ids,
                        pending_value=int(
                            state["pending_value"]
                        ),
                        pending_bits=int(
                            state["pending_bits"]
                        ),
                    )
                )

                if packed_bytes:

                    written = output.write(
                        packed_bytes
                    )

                    if written != len(packed_bytes):

                        raise IOError(
                            "Incomplete write to token output."
                        )

                # Update state only after the output bytes
                # have been appended successfully.
                state["pending_value"] = (
                    next_pending_value
                )

                state["pending_bits"] = (
                    next_pending_bits
                )

                state["documents_encoded"] += len(
                    encodings
                )

                state["text_tokens"] += (
                    text_token_count
                )

                state["eos_count"] += len(
                    encodings
                )

                state["tokens_written"] += (
                    total_token_count
                )

                for length in document_lengths:

                    state["length_histogram"][
                        length_bucket(length)
                    ] += 1

                    current_min = state[
                        "min_document_tokens"
                    ]

                    if (
                        current_min is None
                        or length < current_min
                    ):

                        state["min_document_tokens"] = length

                    if length > state["max_document_tokens"]:

                        state["max_document_tokens"] = length

            # Rows include null/empty values, if any.
            state["rows_processed"] = rows_scanned

            batches_since_checkpoint += 1

            if (
                batches_since_checkpoint
                >= CHECKPOINT_EVERY_BATCHES
            ):

                output.flush()
                os.fsync(output.fileno())

                elapsed = max(
                    time.perf_counter() - run_start,
                    0.001,
                )

                new_tokens = (
                    state["tokens_written"] - tokens_at_start
                )

                tokens_per_second = (
                    new_tokens / elapsed
                )

                save_json_atomic(
                    PROGRESS_PATH,
                    progress,
                )

                logger.info(
                    "%s | rows=%s/%s | documents=%s | "
                    "tokens=%s | speed=%.0f tokens/s",
                    split.upper(),
                    f"{state['rows_processed']:,}",
                    f"{expected_rows:,}",
                    f"{state['documents_encoded']:,}",
                    f"{state['tokens_written']:,}",
                    tokens_per_second,
                )

                batches_since_checkpoint = 0

        # ----------------------------------------------------
        # Final validation
        # ----------------------------------------------------

        if rows_scanned != expected_rows:

            raise RuntimeError(
                f"Input scan count mismatch for {split}: "
                f"expected={expected_rows}, actual={rows_scanned}"
            )

        if state["rows_processed"] != expected_rows:

            state["rows_processed"] = rows_scanned

        if (
            state["tokens_written"]
            != state["text_tokens"] + state["eos_count"]
        ):

            raise RuntimeError(
                f"Token accounting mismatch for {split}."
            )

        if (
            state["documents_encoded"]
            != state["eos_count"]
        ):

            raise RuntimeError(
                f"EOS/document count mismatch for {split}."
            )

        # ----------------------------------------------------
        # Flush final partially-filled byte
        # ----------------------------------------------------

        pending_bits = int(
            state["pending_bits"]
        )

        pending_value = int(
            state["pending_value"]
        )

        final_padding_bits = 0

        if pending_bits:

            output.write(
                bytes([pending_value])
            )

            final_padding_bits = (
                8 - pending_bits
            )

        output.flush()
        os.fsync(output.fileno())

        state["pending_value"] = 0
        state["pending_bits"] = 0

        state["final_padding_bits"] = (
            final_padding_bits
        )

        state["elapsed_seconds"] += (
            time.perf_counter() - run_start
        )

        state["complete"] = True

        state["packed_bytes"] = (
            state["tokens_written"] * BIT_WIDTH + 7
        ) // 8

        actual_size = output_path.stat().st_size

        if actual_size != state["packed_bytes"]:

            raise IOError(
                f"Packed file size mismatch for {split}: "
                f"expected={state['packed_bytes']}, "
                f"actual={actual_size}"
            )

        save_json_atomic(
            PROGRESS_PATH,
            progress,
        )

    logger.info("-" * 70)
    logger.info("COMPLETED SPLIT: %s", split.upper())
    logger.info(
        "Documents: %s",
        f"{state['documents_encoded']:,}",
    )
    logger.info(
        "Text tokens: %s",
        f"{state['text_tokens']:,}",
    )
    logger.info(
        "EOS tokens: %s",
        f"{state['eos_count']:,}",
    )
    logger.info(
        "Total tokens: %s",
        f"{state['tokens_written']:,}",
    )
    logger.info(
        "Packed size: %.2f MiB",
        state["packed_bytes"] / (1024 * 1024),
    )
    logger.info("-" * 70)


# ============================================================
# Final output manifest
# ============================================================

def build_final_manifest(
    progress: dict,
    eos_representation: str,
    tokenizer_hash: str,
    prepared_manifest_hash: str,
) -> dict:

    split_results = {}

    total_documents = 0
    total_text_tokens = 0
    total_eos_tokens = 0
    total_tokens = 0
    total_bytes = 0

    for split, path in OUTPUT_FILES.items():

        state = progress["splits"][split]

        if not state["complete"]:

            raise RuntimeError(
                f"{split} is not complete."
            )

        token_count = int(
            state["tokens_written"]
        )

        expected_bytes = (
            token_count * BIT_WIDTH + 7
        ) // 8

        actual_bytes = path.stat().st_size

        if actual_bytes != expected_bytes:

            raise IOError(
                f"Final file size mismatch for {split}."
            )

        # Verify the packed stream can be decoded.
        probe_count = min(
            token_count,
            128,
        )

        if probe_count:

            probe = read_u13_slice(
                path,
                start_token=0,
                count=probe_count,
            )

            if (
                probe.size != probe_count
                or int(probe.max()) >= VOCAB_SIZE
            ):

                raise RuntimeError(
                    f"Packed output verification failed for {split}."
                )

            tail_count = min(
                token_count,
                128,
            )

            tail = read_u13_slice(
                path,
                start_token=token_count - tail_count,
                count=tail_count,
            )

            if (
                tail.size != tail_count
                or int(tail.max()) >= VOCAB_SIZE
            ):

                raise RuntimeError(
                    f"Packed output tail verification failed for {split}."
                )

        # Number of non-overlapping 512-context windows.
        #
        # Each training sample needs 513 stored tokens:
        # x = tokens[i : i+512]
        # y = tokens[i+1 : i+513]
        #
        # The next sample starts 512 tokens later.

        block_count = (
            max(
                0,
                (token_count - 1) // CONTEXT_LENGTH,
            )
            if token_count
            else 0
        )

        tokens_covered_by_blocks = (
            block_count * CONTEXT_LENGTH + 1
            if block_count
            else 0
        )

        tail_tokens_preserved = (
            token_count - tokens_covered_by_blocks
        )

        uint16_equivalent_bytes = (
            token_count * 2
        )

        saved_bytes = (
            uint16_equivalent_bytes - actual_bytes
        )

        documents = int(
            state["documents_encoded"]
        )

        text_tokens = int(
            state["text_tokens"]
        )

        eos_tokens = int(
            state["eos_count"]
        )

        split_results[split] = {
            "file": path.name,

            "documents": documents,

            "text_tokens": text_tokens,
            "eos_tokens": eos_tokens,
            "total_tokens": token_count,

            "average_text_tokens_per_document": (
                round(text_tokens / documents, 4)
                if documents
                else 0
            ),

            "min_document_tokens": (
                state["min_document_tokens"]
            ),

            "max_document_tokens": (
                state["max_document_tokens"]
            ),

            "document_token_length_histogram": (
                state["length_histogram"]
            ),

            "null_rows": state["null_rows"],
            "empty_rows": state["empty_rows"],

            "context_length": CONTEXT_LENGTH,
            "sample_token_length": SAMPLE_TOKEN_LENGTH,

            "non_overlapping_blocks": block_count,
            "tokens_covered_by_blocks": tokens_covered_by_blocks,
            "tail_tokens_preserved": tail_tokens_preserved,

            "storage": {
                "format": FORMAT_NAME,
                "bit_width": BIT_WIDTH,
                "bytes_per_token": BIT_WIDTH / 8,
                "byte_order": "little",
                "bit_order": "least-significant-bit first",

                "file_bytes": actual_bytes,

                "equivalent_uint16_bytes": (
                    uint16_equivalent_bytes
                ),

                "bytes_saved_vs_uint16": saved_bytes,
            },

            "final_padding_bits": (
                state["final_padding_bits"]
            ),

            "sha256": sha256_file(path),

            "elapsed_seconds": round(
                state["elapsed_seconds"],
                2,
            ),
        }

        total_documents += documents
        total_text_tokens += text_tokens
        total_eos_tokens += eos_tokens
        total_tokens += token_count
        total_bytes += actual_bytes

    if total_tokens != total_text_tokens + total_eos_tokens:

        raise RuntimeError(
            "Global token accounting mismatch."
        )

    if total_documents != total_eos_tokens:

        raise RuntimeError(
            "Global EOS/document count mismatch."
        )

    return {
        "version": 1,

        "format": FORMAT_NAME,

        "metadata": {
            "project": "Jamshid",
            "created_at_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(),
            ),
        },

        "tokenizer": {
            "file": str(TOKENIZER_PATH),
            "sha256": tokenizer_hash,
            "vocab_size": VOCAB_SIZE,
            "eos_id": EOS_ID,
            "eos_token_representation": eos_representation,
        },

        "source": {
            "directory": str(PREPARED_DIR),
            "prepared_manifest_sha256": prepared_manifest_hash,
            "text_column": TEXT_COLUMN,
            "split_sources": {
                split: path.name
                for split, path in INPUT_FILES.items()
            },
        },

        "tokenization": {
            "method": "HekmatTokenizer.encode_batch",

            "workers": TOKENIZER_WORKERS,
            "batch_size": BATCH_SIZE,

            "allow_special": False,

            "automatic_bos": False,
            "automatic_eos": False,

            "manual_eos_insertion": True,
            "eos_id": EOS_ID,

            "document_boundary": "EOS",

            "truncation": False,
            "padding": False,

            "context_length": CONTEXT_LENGTH,
            "sample_token_length": SAMPLE_TOKEN_LENGTH,
        },

        "storage": {
            "format": FORMAT_NAME,

            "description": (
                "Continuous 13-bit packed token stream. "
                "No document strings, JSON token arrays, "
                "padding tokens or per-document indexes."
            ),

            "bit_width": BIT_WIDTH,
            "maximum_token_id": BIT_MASK,

            "byte_order": "little",
            "bit_order": "least-significant-bit first",

            "bytes_per_token": BIT_WIDTH / 8,

            "reader_function": "read_u13_slice",

            "random_access": True,
        },

        "totals": {
            "documents": total_documents,

            "text_tokens": total_text_tokens,
            "eos_tokens": total_eos_tokens,
            "tokens": total_tokens,

            "packed_bytes": total_bytes,
            "packed_mib": round(
                total_bytes / (1024 * 1024),
                3,
            ),

            "equivalent_uint16_bytes": (
                total_tokens * 2
            ),

            "bytes_saved_vs_uint16": (
                total_tokens * 2 - total_bytes
            ),
        },

        "splits": split_results,
    }


# ============================================================
# Main
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    setup_logging()

    start_time = time.perf_counter()

    logger.info("=" * 70)
    logger.info("JAMSHID TOKENIZATION PIPELINE")
    logger.info("=" * 70)

    # --------------------------------------------------------
    # 1. Verify bit packing
    # --------------------------------------------------------

    test_bitpacking()

    # --------------------------------------------------------
    # 2. Validate prepared input files
    # --------------------------------------------------------

    input_info, prepared_manifest_hash = (
        validate_prepared_inputs()
    )

    # --------------------------------------------------------
    # 3. Load tokenizer
    # --------------------------------------------------------

    tokenizer, eos_representation = load_tokenizer()

    tokenizer_hash = sha256_file(
        TOKENIZER_PATH
    )

    logger.info(
        "Tokenizer SHA-256: %s",
        tokenizer_hash,
    )

    # --------------------------------------------------------
    # 4. Initialize or resume checkpoint
    # --------------------------------------------------------

    job_config = create_job_config(
        input_info=input_info,
        prepared_manifest_hash=prepared_manifest_hash,
        tokenizer_hash=tokenizer_hash,
    )

    progress = initialize_checkpoint(
        job_config
    )

    # --------------------------------------------------------
    # 5. Tokenize each split independently
    # --------------------------------------------------------

    for split in (
        "train",
        "validation",
        "test",
    ):

        process_split(
            split=split,
            tokenizer=tokenizer,
            progress=progress,
            expected_rows=input_info[split]["rows"],
        )

    # --------------------------------------------------------
    # 6. Create final manifest
    # --------------------------------------------------------

    manifest = build_final_manifest(
        progress=progress,
        eos_representation=eos_representation,
        tokenizer_hash=tokenizer_hash,
        prepared_manifest_hash=prepared_manifest_hash,
    )

    save_json_atomic(
        MANIFEST_PATH,
        manifest,
    )

    elapsed = time.perf_counter() - start_time

    logger.info("=" * 70)
    logger.info("TOKENIZATION COMPLETED")
    logger.info("=" * 70)

    for split in (
        "train",
        "validation",
        "test",
    ):

        info = manifest["splits"][split]

        logger.info(
            "%s | documents=%s | tokens=%s | size=%.2f MiB",
            split.upper(),
            f"{info['documents']:,}",
            f"{info['total_tokens']:,}",
            info["storage"]["file_bytes"] / (1024 * 1024),
        )

    logger.info("-" * 70)

    logger.info(
        "Total documents: %s",
        f"{manifest['totals']['documents']:,}",
    )

    logger.info(
        "Total text tokens: %s",
        f"{manifest['totals']['text_tokens']:,}",
    )

    logger.info(
        "Total EOS tokens: %s",
        f"{manifest['totals']['eos_tokens']:,}",
    )

    logger.info(
        "Total tokens: %s",
        f"{manifest['totals']['tokens']:,}",
    )

    logger.info(
        "Total packed size: %.2f MiB",
        manifest["totals"]["packed_mib"],
    )

    logger.info(
        "Equivalent uint16 size: %.2f MiB",
        manifest["totals"]["equivalent_uint16_bytes"]
        / (1024 * 1024),
    )

    logger.info(
        "Space saved: %.2f MiB",
        manifest["totals"]["bytes_saved_vs_uint16"]
        / (1024 * 1024),
    )

    logger.info(
        "Total run time: %.2f seconds",
        elapsed,
    )

    logger.info(
        "Output directory: %s",
        OUTPUT_DIR,
    )

    logger.info(
        "Manifest: %s",
        MANIFEST_PATH,
    )

    logger.info("=" * 70)


if __name__ == "__main__":
    main()
