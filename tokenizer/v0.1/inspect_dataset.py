
import json
import hashlib
import statistics
import time

from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"E:\PROJECT\JAMSHID\LABORATORY\TOKENIZER\V0.1\TOKENIZER_DATASET"
)

OUTPUT_FILE = ROOT.parent / "dataset_inspection.json"

BATCH_SIZE = 4096

SAMPLE_COUNT = 5
SAMPLE_MAX_CHARS = 1000

MIN_TEXT_LENGTH = 0


# ============================================================
# DATA SOURCES
# ============================================================

SOURCES = {
    "culturax_english": "English",
    "culturax_persian": "Persian",
    "fineweb_english": "English",
    "finewiki_english": "English",
    "finewiki_persian": "Persian",
    "naab_persian": "Persian",
}


# ============================================================
# HELPERS
# ============================================================

def format_number(value):
    return f"{value:,}"


def format_bytes(size):
    units = ["B", "KB", "MB", "GB", "TB"]

    value = float(size)

    for unit in units:
        if value < 1024:
            return f"{value:.2f} {unit}"

        value /= 1024

    return f"{value:.2f} PB"


def create_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ============================================================
# INSPECT SINGLE SOURCE
# ============================================================

def inspect_source(source_name, language):

    source_path = ROOT / source_name

    parquet_files = sorted(
        source_path.glob("*.parquet")
    )

    if not parquet_files:
        print(f"\nWARNING: No Parquet files in {source_name}")
        return None

    stats = {
        "source": source_name,
        "language": language,

        "files": [],

        "documents": 0,
        "empty_documents": 0,
        "invalid_documents": 0,
        "short_documents": 0,

        "total_characters": 0,

        "min_length": None,
        "max_length": 0,

        "length_sum": 0,

        "length_samples": [],

        "unique_hashes": set(),
        "duplicate_documents": 0,

        "samples": [],

        "file_size_bytes": 0,
    }

    print("\n" + "=" * 75)
    print(f"SOURCE: {source_name}")
    print(f"LANGUAGE: {language}")
    print("=" * 75)

    for parquet_file in parquet_files:

        file_size = parquet_file.stat().st_size

        stats["file_size_bytes"] += file_size

        parquet_stats = {
            "filename": parquet_file.name,
            "size_bytes": file_size,
            "rows": 0,
        }

        parquet_file_obj = pq.ParquetFile(parquet_file)

        row_groups = parquet_file_obj.metadata.num_row_groups

        print(
            f"\nFile: {parquet_file.name} | "
            f"Size: {format_bytes(file_size)} | "
            f"Row Groups: {row_groups}"
        )

        with tqdm(
            total=parquet_file_obj.metadata.num_rows,
            desc=parquet_file.name,
            unit="docs",
        ) as progress:

            for batch in parquet_file_obj.iter_batches(
                batch_size=BATCH_SIZE,
                columns=["text"],
            ):

                texts = batch.column("text").to_pylist()

                for text in texts:

                    stats["documents"] += 1
                    parquet_stats["rows"] += 1

                    if text is None:
                        stats["invalid_documents"] += 1
                        continue

                    if not isinstance(text, str):
                        stats["invalid_documents"] += 1
                        continue

                    text = text.strip()

                    if not text:
                        stats["empty_documents"] += 1
                        continue

                    length = len(text)

                    if length < MIN_TEXT_LENGTH:
                        stats["short_documents"] += 1
                        continue

                    stats["total_characters"] += length
                    stats["length_sum"] += length

                    if (
                        stats["min_length"] is None
                        or length < stats["min_length"]
                    ):
                        stats["min_length"] = length

                    stats["max_length"] = max(
                        stats["max_length"],
                        length,
                    )

                    stats["length_samples"].append(length)

                    # Document-level duplicate detection.
                    digest = create_hash(text)

                    if digest in stats["unique_hashes"]:
                        stats["duplicate_documents"] += 1
                    else:
                        stats["unique_hashes"].add(digest)

                    # Collect representative samples.
                    if len(stats["samples"]) < SAMPLE_COUNT:
                        stats["samples"].append({
                            "length": length,
                            "preview": text[:SAMPLE_MAX_CHARS],
                        })

                progress.update(len(texts))

        stats["files"].append(parquet_stats)

    # ========================================================
    # CALCULATE STATISTICS
    # ========================================================

    valid_documents = (
        stats["documents"]
        - stats["empty_documents"]
        - stats["invalid_documents"]
    )

    if stats["length_samples"]:

        lengths = stats["length_samples"]

        stats["mean_length"] = (
            stats["length_sum"] / len(lengths)
        )

        stats["median_length"] = statistics.median(lengths)

    else:

        stats["mean_length"] = 0
        stats["median_length"] = 0

    stats["valid_documents"] = valid_documents

    stats["unique_documents"] = (
        len(stats["unique_hashes"])
    )

    # Remove internal data structures before serialization.
    stats.pop("unique_hashes")
    stats.pop("length_samples")

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\nSOURCE SUMMARY")
    print("-" * 75)

    print("Files:", len(parquet_files))

    print("Total documents:", format_number(stats["documents"]))

    print(
        "Valid documents:",
        format_number(stats["valid_documents"]),
    )

    print(
        "Empty documents:",
        format_number(stats["empty_documents"]),
    )

    print(
        "Invalid documents:",
        format_number(stats["invalid_documents"]),
    )

    print(
        "Duplicate documents:",
        format_number(stats["duplicate_documents"]),
    )

    print(
        "Total characters:",
        format_number(stats["total_characters"]),
    )

    print("Mean length:", f"{stats['mean_length']:.2f}")

    print("Median length:", f"{stats['median_length']:.2f}")

    print("Minimum length:", stats["min_length"])

    print("Maximum length:", stats["max_length"])

    print(
        "Total file size:",
        format_bytes(stats["file_size_bytes"]),
    )

    return stats


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 75)
    print("JAMSHID DATASET INSPECTION")
    print("=" * 75)

    print("Dataset:", ROOT)

    if not ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {ROOT}"
        )

    results = {
        "dataset_path": str(ROOT),
        "sources": {},
        "global": {},
    }

    for source_name, language in SOURCES.items():

        source_result = inspect_source(
            source_name,
            language,
        )

        if source_result is not None:

            results["sources"][source_name] = source_result

    # ========================================================
    # GLOBAL STATISTICS
    # ========================================================

    total_documents = 0
    total_valid = 0
    total_empty = 0
    total_invalid = 0
    total_duplicates = 0
    total_characters = 0
    total_size = 0

    language_stats = {
        "Persian": {
            "documents": 0,
            "characters": 0,
        },
        "English": {
            "documents": 0,
            "characters": 0,
        },
    }

    for source in results["sources"].values():

        total_documents += source["documents"]
        total_valid += source["valid_documents"]

        total_empty += source["empty_documents"]
        total_invalid += source["invalid_documents"]

        total_duplicates += source["duplicate_documents"]

        total_characters += source["total_characters"]
        total_size += source["file_size_bytes"]

        language = source["language"]

        language_stats[language]["documents"] += (
            source["valid_documents"]
        )

        language_stats[language]["characters"] += (
            source["total_characters"]
        )

    results["global"] = {
        "total_documents": total_documents,
        "valid_documents": total_valid,

        "empty_documents": total_empty,
        "invalid_documents": total_invalid,

        "duplicate_documents": total_duplicates,

        "total_characters": total_characters,
        "total_file_size_bytes": total_size,

        "language_distribution": language_stats,
    }

    # ========================================================
    # SAVE JSON
    # ========================================================

    def json_serializer(obj):

        if isinstance(obj, Path):
            return str(obj)

        raise TypeError(
            f"Type not serializable: {type(obj)}"
        )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
            default=json_serializer,
        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    elapsed = time.perf_counter() - start_time

    print("\n")
    print("=" * 75)
    print("GLOBAL DATASET SUMMARY")
    print("=" * 75)

    print("Total documents:", format_number(total_documents))
    print("Valid documents:", format_number(total_valid))

    print("Empty documents:", format_number(total_empty))
    print("Invalid documents:", format_number(total_invalid))

    print("Duplicate documents:", format_number(total_duplicates))

    print("Total characters:", format_number(total_characters))

    print("Total file size:", format_bytes(total_size))

    print("\nLANGUAGE DISTRIBUTION")
    print("-" * 75)

    for language, data in language_stats.items():

        percentage = (
            data["characters"] / total_characters * 100
            if total_characters else 0
        )

        print(f"\n{language}")

        print(
            "Documents:",
            format_number(data["documents"]),
        )

        print(
            "Characters:",
            format_number(data["characters"]),
        )

        print(
            "Character percentage:",
            f"{percentage:.2f}%",
        )

    print("\nExecution time:", f"{elapsed:.2f} seconds")

    print("Report saved:", OUTPUT_FILE)

    print("=" * 75)


if __name__ == "__main__":
    main()
