
import os
import gc
import json
import hashlib

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from datasets import load_dataset
from tqdm.auto import tqdm


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_NAME = "Zoomit Persian"

DATASET_REPO = "AIgenius1/zoomit-persian-pretraining-dataset"

DATASET_CONFIG = None

DATASET_SPLIT = "train"

DATASET_LIMIT = None
# None = Download all available rows


# ==========================================
# STORAGE CONFIGURATION
# ==========================================

HF_TOKEN = os.getenv("HF_TOKEN")

OUTPUT_DIR = Path("zoomit_persian_dataset")

MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

MAX_ROWS_PER_FILE = 50_000

BATCH_SIZE = 512

COMPRESSION = "zstd"


# ==========================================
# DATASET SIGNATURE
# ==========================================

def dataset_signature():

    payload = {
        "repo": DATASET_REPO,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "limit": DATASET_LIMIT,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# ==========================================
# MANIFEST
# ==========================================

def load_manifest():

    if not MANIFEST_PATH.exists():
        return {}

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def save_manifest(manifest):

    temp = MANIFEST_PATH.with_suffix(".tmp")

    with open(
        temp,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=2
        )

        f.flush()
        os.fsync(f.fileno())

    os.replace(temp, MANIFEST_PATH)


def initialize_dataset(manifest):

    signature = dataset_signature()

    if DATASET_NAME not in manifest:

        manifest[DATASET_NAME] = {
            "signature": signature,
            "row_offset": 0,
            "total_documents": 0,
            "next_part": 0,
            "status": "pending",
        }

    elif manifest[DATASET_NAME]["signature"] != signature:

        raise ValueError(
            "Dataset configuration changed. "
            "Use a new output directory or reset the dataset."
        )

    return manifest[DATASET_NAME]


# ==========================================
# PARQUET VALIDATION
# ==========================================

def read_part_metadata(path):

    try:

        metadata = pq.read_metadata(path)

        if metadata.num_rows <= 0:
            return None

        custom = metadata.metadata or {}

        required = [
            b"next_row_offset",
            b"total_documents",
            b"part_index",
        ]

        if not all(key in custom for key in required):
            return None

        return {
            "row_offset": int(custom[b"next_row_offset"]),
            "total_documents": int(custom[b"total_documents"]),
            "part_index": int(custom[b"part_index"]),
        }

    except Exception:

        return None


# ==========================================
# RECOVERY
# ==========================================

def recover_state(info):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in OUTPUT_DIR.glob("*.tmp"):
        path.unlink(missing_ok=True)

    parts = sorted(
        OUTPUT_DIR.glob("part-*.parquet")
    )

    recovered = []

    for path in parts:

        metadata = read_part_metadata(path)

        if metadata is None:

            raise RuntimeError(
                f"Invalid Parquet file: {path}"
            )

        recovered.append(metadata)

    recovered.sort(
        key=lambda x: x["part_index"]
    )

    for item in recovered:

        info["next_part"] = max(
            info["next_part"],
            item["part_index"] + 1
        )

        info["row_offset"] = max(
            info["row_offset"],
            item["row_offset"]
        )

        info["total_documents"] = max(
            info["total_documents"],
            item["total_documents"]
        )

    return info


# ==========================================
# ATOMIC PARQUET WRITER
# ==========================================

def write_batch(
    batch,
    info,
    manifest,
    next_row_offset
):

    if not batch:
        return

    part_index = info["next_part"]

    filename = f"part-{part_index:06d}.parquet"

    final_path = OUTPUT_DIR / filename

    temp_path = OUTPUT_DIR / f"{filename}.tmp"

    total_after = (
        info["total_documents"] + len(batch)
    )

    table = pa.Table.from_pylist(batch)

    metadata = {
        b"next_row_offset": str(
            next_row_offset
        ).encode(),

        b"total_documents": str(
            total_after
        ).encode(),

        b"part_index": str(
            part_index
        ).encode(),
    }

    table = table.replace_schema_metadata(
        metadata
    )

    try:

        pq.write_table(
            table,
            temp_path,
            compression=COMPRESSION,
            use_dictionary=False,
        )

        # Validate output

        if read_part_metadata(temp_path) is None:

            raise IOError(
                f"Parquet validation failed: {filename}"
            )

        # Atomic commit

        os.replace(
            temp_path,
            final_path
        )

        # Update checkpoint

        info["total_documents"] = total_after

        info["row_offset"] = next_row_offset

        info["next_part"] = part_index + 1

        info["status"] = "in_progress"

        save_manifest(manifest)

    finally:

        del table

        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

def load_zoomit_dataset():

    kwargs = {
        "path": DATASET_REPO,
        "split": DATASET_SPLIT,
        "streaming": True,
        "token": HF_TOKEN,
    }

    if DATASET_CONFIG is not None:
        kwargs["name"] = DATASET_CONFIG

    dataset = load_dataset(**kwargs)

    return dataset


# ==========================================
# PROCESS DATASET
# ==========================================

def save_zoomit_dataset():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = load_manifest()

    info = initialize_dataset(manifest)

    recover_state(info)

    save_manifest(manifest)

    total = info["total_documents"]

    row_offset = info["row_offset"]

    print("=" * 65)

    print("Dataset:", DATASET_NAME)

    print("Repository:", DATASET_REPO)

    print("Saved rows:", f"{total:,}")

    print("Resume offset:", f"{row_offset:,}")

    print("Next part:", info["next_part"])

    print("=" * 65)

    if (
        DATASET_LIMIT is not None
        and total >= DATASET_LIMIT
    ):

        info["status"] = "completed"

        save_manifest(manifest)

        return

    dataset = load_zoomit_dataset()

    print("\nDataset columns:")

    print(dataset.features)

    columns = list(dataset.features.keys())

    print("\nNumber of columns:", len(columns))

    print("Column names:", columns)

    batch = []

    last_row_offset = row_offset

    try:

        progress = tqdm(
            desc="Downloading Zoomit Persian",
            unit="rows"
        )

        for row_index, row in enumerate(dataset):

            if row_index < row_offset:
                continue

            # Preserve ALL columns

            clean_row = {
                column: row.get(column)
                for column in columns
            }

            batch.append(clean_row)

            last_row_offset = row_index + 1

            progress.update(1)

            reached_limit = (
                DATASET_LIMIT is not None
                and total + len(batch) >= DATASET_LIMIT
            )

            if (
                len(batch) >= MAX_ROWS_PER_FILE
                or reached_limit
            ):

                write_batch(
                    batch=batch,
                    info=info,
                    manifest=manifest,
                    next_row_offset=last_row_offset
                )

                total = info["total_documents"]

                batch.clear()

                gc.collect()

            if (
                DATASET_LIMIT is not None
                and total >= DATASET_LIMIT
            ):

                break

        progress.close()

        # Save remaining rows

        if batch:

            write_batch(
                batch=batch,
                info=info,
                manifest=manifest,
                next_row_offset=last_row_offset
            )

            batch.clear()

        # Mark completion

        if (
            DATASET_LIMIT is None
            or total >= DATASET_LIMIT
        ):

            info["status"] = "completed"

        save_manifest(manifest)

    finally:

        batch.clear()

        del dataset

        gc.collect()

    print("\n" + "=" * 65)

    print("ZOOMIT DATASET COMPLETED")

    print("Total rows:", info["total_documents"])

    print("Parquet files:", info["next_part"])

    print("Status:", info["status"])

    print("Output:", OUTPUT_DIR)

    print("=" * 65)


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":

    save_zoomit_dataset()
