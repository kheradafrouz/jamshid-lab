
import os
import gc
import json
import hashlib

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from datasets import load_dataset
from tqdm.auto import tqdm


# CONFIGURATION

DATASET_LIMITS = {
    "FineWeb English": 50_000,
    "FineWiki English": 50_000,
    "CulturaX English": 50_000,
    "CulturaX Persian": 250_000,
    "FineWiki Persian": 200_000,
    "Naab Persian": 300_000,
    "Zoomit Persian": None,  # Download all available rows
}


DATASETS = {
    "FineWeb English": {
        "type": "parquet",
        "repo": "HuggingFaceFW/fineweb",
        "files": [
            "data/CC-MAIN-2025-26/000_00000.parquet"
        ],
    },

    "FineWiki English": {
        "type": "parquet",
        "repo": "HuggingFaceFW/finewiki",
        "files": [
            "data/enwiki/000_00000.parquet"
        ],
    },

    "CulturaX English": {
        "type": "parquet",
        "repo": "uonlp/CulturaX",
        "files": [
            "en/en_part_00000.parquet"
        ],
    },

    "CulturaX Persian": {
        "type": "parquet",
        "repo": "uonlp/CulturaX",
        "files": [
            "fa/fa_part_00001.parquet",
            "fa/fa_part_00000.parquet",
        ],
    },

    "FineWiki Persian": {
        "type": "parquet",
        "repo": "HuggingFaceFW/finewiki",
        "files": [
            "data/fawiki/000_00000.parquet",
            "data/fawiki/000_00001.parquet",
        ],
    },

    "Naab Persian": {
        "type": "text",
        "repo": "SLPL/naab",
        "files": [
            f"data/train-{i:05d}-of-00126.txt"
            for i in [5, 4, 3, 2, 1]
        ],
    },

    "Zoomit Persian": {
        "type": "hub",
        "repo": "AIgenius1/zoomit-persian-pretraining-dataset",
        "split": "train",
        "config": None,
        "files": ["__hub_dataset__"],
    },
}


# STORAGE CONFIGURATION

# Public datasets can be downloaded without a token.
# Set HF_TOKEN when authentication is required.
HF_TOKEN = os.getenv("HF_TOKEN")


OUTPUT_DIR = Path("tokenizer_dataset")

MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

MAX_ROWS_PER_FILE = 50_000

PARQUET_BATCH_SIZE = 512

COMPRESSION = "zstd"


# PATH HELPERS

def dataset_folder(name):

    return (
        OUTPUT_DIR /
        name.lower().replace(" ", "_")
    )


def dataset_signature(name, config):

    payload = {
        "name": name,
        "repo": config["repo"],
        "type": config["type"],
        "files": config["files"],
        "split": config.get("split"),
        "config": config.get("config"),
        "limit": DATASET_LIMITS.get(name),
    }

    encoded = json.dumps(
        payload,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# MANIFEST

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


def initialize_dataset(name, config, manifest):

    signature = dataset_signature(
        name,
        config
    )

    if name not in manifest:

        manifest[name] = {
            "signature": signature,
            "source_index": 0,
            "row_offset": 0,
            "total_documents": 0,
            "next_part": 0,
            "status": "pending",
        }

    elif manifest[name]["signature"] != signature:

        raise ValueError(
            f"Dataset configuration changed: {name}. "
            "Use a new output directory or reset this dataset."
        )

    return manifest[name]


# PARQUET VALIDATION

def read_part_metadata(path):

    try:

        metadata = pq.read_metadata(path)

        if metadata.num_rows <= 0:
            return None

        if "text" not in metadata.schema.names:
            return None

        custom = metadata.metadata or {}

        required = [
            b"source_index",
            b"next_row_offset",
            b"total_documents",
            b"part_index",
        ]

        if not all(key in custom for key in required):
            return None

        return {
            "source_index": int(custom[b"source_index"]),
            "row_offset": int(custom[b"next_row_offset"]),
            "total_documents": int(custom[b"total_documents"]),
            "part_index": int(custom[b"part_index"]),
        }

    except Exception:
        return None


# RECOVERY

def recover_state(name, config, info):

    folder = dataset_folder(name)

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove unfinished temporary files

    for path in folder.glob("*.tmp"):
        path.unlink(missing_ok=True)

    # Read existing parquet files

    parts = sorted(
        folder.glob("part-*.parquet")
    )

    recovered = []

    for path in parts:

        metadata = read_part_metadata(path)

        if metadata is None:

            raise RuntimeError(
                f"Invalid or legacy Parquet file: {path}. "
                "Back up or remove this file before resuming."
            )

        recovered.append(metadata)

    # Recover the latest committed position

    recovered.sort(
        key=lambda x: x["part_index"]
    )

    for item in recovered:

        if item["part_index"] >= info["next_part"]:

            info["next_part"] = item["part_index"] + 1

        # A committed parquet file is authoritative
        # for its corresponding checkpoint.

        current_position = (
            info["source_index"],
            info["row_offset"]
        )

        recovered_position = (
            item["source_index"],
            item["row_offset"]
        )

        if recovered_position > current_position:

            info["source_index"] = item["source_index"]
            info["row_offset"] = item["row_offset"]

        info["total_documents"] = max(
            info["total_documents"],
            item["total_documents"]
        )

    return info


# ATOMIC CHECKPOINT WRITER

def write_batch(
    batch,
    folder,
    info,
    manifest,
    name,
    source_index,
    next_row_offset,
):

    if not batch:
        return

    part_index = info["next_part"]

    filename = f"part-{part_index:06d}.parquet"

    final_path = folder / filename

    temp_path = folder / f"{filename}.tmp"

    total_after = (
        info["total_documents"] + len(batch)
    )

    table = pa.Table.from_pydict({
        "text": batch
    })

    metadata = {
        b"source_index": str(source_index).encode(),
        b"next_row_offset": str(next_row_offset).encode(),
        b"total_documents": str(total_after).encode(),
        b"part_index": str(part_index).encode(),
    }

    table = table.replace_schema_metadata(metadata)

    try:

        pq.write_table(
            table,
            temp_path,
            compression=COMPRESSION,
            use_dictionary=False,
        )

        # Validate temporary file

        if read_part_metadata(temp_path) is None:

            raise IOError(
                f"Parquet validation failed: {filename}"
            )

        # Commit output

        os.replace(
            temp_path,
            final_path
        )

        # Update checkpoint only after commit

        info["total_documents"] = total_after

        info["source_index"] = source_index

        info["row_offset"] = next_row_offset

        info["next_part"] = part_index + 1

        info["status"] = "in_progress"

        save_manifest(manifest)

    finally:

        del table

        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


# STREAM SINGLE SOURCE FILE

def extract_text(row):
    """
    Convert a dataset row into one training document.
    Prefer common content fields, then fall back to all non-empty strings.
    """

    for field in (
        "text", "content", "article", "body", "document", "raw_text"
    ):
        value = row.get(field)

        if isinstance(value, str) and value.strip():
            return value.strip()

    values = [
        value.strip()
        for value in row.values()
        if isinstance(value, str) and value.strip()
    ]

    return "\\n\\n".join(values) if values else None


# STREAM SINGLE SOURCE FILE

def stream_source_file(
    name,
    config,
    source_file,
    row_offset
):

    if config["type"] == "hub":

        kwargs = {
            "split": config.get("split", "train"),
            "streaming": True,
            "token": HF_TOKEN,
        }

        if config.get("config") is not None:
            kwargs["name"] = config["config"]

        dataset = load_dataset(
            config["repo"],
            **kwargs
        )

    else:

        uri = (
            f"hf://datasets/"
            f"{config['repo']}/"
            f"{source_file}"
        )

        if config["type"] == "parquet":

            dataset = load_dataset(
                "parquet",
                data_files={"train": [uri]},
                split="train",
                streaming=True,
                columns=["text"],
                batch_size=PARQUET_BATCH_SIZE,
                token=HF_TOKEN,
            )

        elif config["type"] == "text":

            dataset = load_dataset(
                "text",
                data_files={"train": [uri]},
                split="train",
                streaming=True,
                token=HF_TOKEN,
            )

        else:

            raise ValueError(
                f"Unknown dataset type: {config['type']}"
            )

    try:

        for row_index, row in enumerate(dataset):

            if row_index < row_offset:
                continue

            text = extract_text(row)

            if not isinstance(text, str) or not text.strip():
                continue

            yield row_index + 1, text

    finally:

        del dataset
        gc.collect()


# PROCESS ONE DATASET

def save_dataset(name, config, manifest):

    folder = dataset_folder(name)

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    info = initialize_dataset(
        name,
        config,
        manifest
    )

    # Recover previous progress

    recover_state(
        name,
        config,
        info
    )

    save_manifest(manifest)

    limit = DATASET_LIMITS.get(name)

    total = info["total_documents"]

    source_index = info["source_index"]

    row_offset = info["row_offset"]

    print("\n" + "=" * 65)
    print(f"Dataset: {name}")
    print(f"Saved documents: {total:,}")
    print(f"Source file index: {source_index}")
    print(f"Source row offset: {row_offset:,}")
    print(f"Next output part: {info['next_part']}")
    print("=" * 65)

    # Already completed

    if limit is not None and total >= limit:

        info["status"] = "completed"

        save_manifest(manifest)

        print(f"{name}: Already completed.")

        return

    files = config["files"]

    if source_index >= len(files):

        info["status"] = "completed"

        save_manifest(manifest)

        return

    batch = []

    try:

        for current_source in range(
            source_index,
            len(files)
        ):

            source_file = files[current_source]

            current_offset = (
                row_offset
                if current_source == source_index
                else 0
            )

            print(
                f"\nSource {current_source + 1}/{len(files)}: "
                f"{source_file}"
            )

            progress = tqdm(
                desc=f"{name} | file {current_source + 1}",
                unit="docs"
            )

            last_row_offset = current_offset

            try:

                stream = stream_source_file(
                    name,
                    config,
                    source_file,
                    current_offset
                )

                for next_row, text in stream:

                    batch.append(text)

                    last_row_offset = next_row

                    progress.update(1)

                    reached_limit = (
                        limit is not None
                        and total + len(batch) >= limit
                    )

                    should_save = (
                        len(batch) >= MAX_ROWS_PER_FILE
                        or reached_limit
                    )

                    if should_save:

                        write_batch(
                            batch=batch,
                            folder=folder,
                            info=info,
                            manifest=manifest,
                            name=name,
                            source_index=current_source,
                            next_row_offset=last_row_offset,
                        )

                        total = info["total_documents"]

                        batch.clear()

                        gc.collect()

                    if (
                        limit is not None
                        and total >= limit
                    ):
                        break

            finally:

                progress.close()

            # Dataset limit reached

            if limit is not None and total >= limit:

                info["status"] = "completed"

                save_manifest(manifest)

                break

            # Save any remaining documents from this source

            if batch:

                write_batch(
                    batch=batch,
                    folder=folder,
                    info=info,
                    manifest=manifest,
                    name=name,
                    source_index=current_source,
                    next_row_offset=last_row_offset,
                )

                total = info["total_documents"]

                batch.clear()

            # Mark current source as completed

            info["source_index"] = current_source + 1

            info["row_offset"] = 0

            info["status"] = "in_progress"

            save_manifest(manifest)

            gc.collect()

        else:

            info["status"] = "completed"

            save_manifest(manifest)

    finally:

        batch.clear()
        gc.collect()

    print("\n" + "=" * 65)
    print(f"Dataset: {name}")
    print(f"Documents: {info['total_documents']:,}")
    print(f"Parquet files: {info['next_part']}")
    print(f"Status: {info['status']}")
    print(f"Output: {folder}")
    print("=" * 65)


# PROCESS ALL DATASETS

def save_all_datasets():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = load_manifest()

    for name, config in DATASETS.items():

        try:

            save_dataset(
                name,
                config,
                manifest
            )

        except KeyboardInterrupt:

            print("\nProcess interrupted by user.")

            raise

        except Exception as error:

            print(
                f"\nERROR in {name}: {error}"
            )

            info = manifest.get(name)

            if info is not None:
                info["status"] = "interrupted"
                save_manifest(manifest)

            continue

    print("\nAll datasets processed!")


# ENTRY POINT

if __name__ == "__main__":
    save_all_datasets()