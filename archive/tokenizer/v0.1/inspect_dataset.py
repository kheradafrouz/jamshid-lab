import argparse
import os
import sys
import random

import pandas as pd
import pyarrow.parquet as pq


def format_size(size):
    """Convert bytes to human-readable format."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def inspect_dataset(file_path, samples=5):
    if not os.path.isfile(file_path):
        print(f"[ERROR] File not found: {file_path}")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("DATASET INSPECTOR")
    print("=" * 80)

    # File information
    file_size = os.path.getsize(file_path)

    print("\n[FILE INFORMATION]")
    print(f"Path          : {os.path.abspath(file_path)}")
    print(f"File size     : {format_size(file_size)}")
    print(f"File size (B) : {file_size:,} bytes")

    # Read parquet metadata
    try:
        parquet_file = pq.ParquetFile(file_path)
        metadata = parquet_file.metadata
        schema = parquet_file.schema_arrow

        print("\n[PARQUET METADATA]")
        print(f"Rows          : {metadata.num_rows:,}")
        print(f"Columns       : {metadata.num_columns:,}")
        print(f"Row groups    : {metadata.num_row_groups:,}")
        print(f"Created by    : {metadata.created_by}")

        print("\n[SCHEMA]")
        print(schema)

        # Load dataset
        print("\n[LOADING DATASET]")
        df = pd.read_parquet(file_path)

    except Exception as e:
        print(f"[ERROR] Cannot read parquet file: {e}")
        sys.exit(1)

    print("\n[DATAFRAME INFORMATION]")
    print(f"Shape         : {df.shape}")
    print(f"Total cells   : {df.size:,}")
    print(f"Memory usage  : {format_size(df.memory_usage(deep=True).sum())}")

    # Column details
    print("\n[COLUMN DETAILS]")
    print("-" * 100)

    total_nulls = 0
    total_empty = 0
    total_chars = 0

    for col in df.columns:
        series = df[col]

        null_count = int(series.isna().sum())
        null_percent = (
            null_count / len(df) * 100 if len(df) else 0
        )

        unique_count = series.nunique(dropna=True)

        print(f"\nColumn          : {col}")
        print(f"Data type       : {series.dtype}")
        print(f"Non-null values : {series.count():,}")
        print(f"Null values     : {null_count:,} ({null_percent:.2f}%)")
        print(f"Unique values   : {unique_count:,}")

        total_nulls += null_count

        if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
            text_values = series.dropna().astype(str)

            empty_count = int(
                text_values.str.strip().eq("").sum()
            )

            lengths = text_values.str.len()

            char_count = int(lengths.sum())
            total_chars += char_count
            total_empty += empty_count

            print(f"Empty strings   : {empty_count:,}")
            print(f"Total chars     : {char_count:,}")
            print(
                f"Avg text length : "
                f"{lengths.mean():.2f}" if len(lengths) else
                "Avg text length : 0"
            )

            if len(lengths):
                print(f"Min text length : {lengths.min():,}")
                print(f"Max text length : {lengths.max():,}")

        elif pd.api.types.is_numeric_dtype(series.dtype):
            print(f"Min value       : {series.min()}")
            print(f"Max value       : {series.max()}")
            print(f"Mean value      : {series.mean()}")

    # Dataset summary
    print("\n" + "=" * 80)
    print("[DATASET SUMMARY]")
    print("=" * 80)

    print(f"Total rows          : {len(df):,}")
    print(f"Total columns       : {len(df.columns):,}")
    print(f"Total null values   : {total_nulls:,}")
    print(f"Total empty strings : {total_empty:,}")
    print(f"Total text chars    : {total_chars:,}")
    print(f"File size           : {format_size(file_size)}")

    # Random samples
    print("\n" + "=" * 80)
    print(f"[RANDOM SAMPLES - {samples} ROWS]")
    print("=" * 80)

    if len(df):
        sample_count = min(samples, len(df))
        sample_df = df.sample(n=sample_count, random_state=42)

        for idx, (_, row) in enumerate(sample_df.iterrows(), 1):
            print(f"\n--- SAMPLE {idx} ---")

            for col in df.columns:
                value = row[col]

                if isinstance(value, str) and len(value) > 500:
                    value = value[:500] + "... [TRUNCATED]"

                print(f"{col}: {value}")

    else:
        print("Dataset is empty.")

    # Column names only
    print("\n" + "=" * 80)
    print("[COLUMN NAMES]")
    print("=" * 80)

    for i, col in enumerate(df.columns, 1):
        print(f"{i:03d}. {col}")

    print("\n" + "=" * 80)
    print("INSPECTION COMPLETED")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a Parquet dataset."
    )

    parser.add_argument(
        "file",
        help="Path to parquet file"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of random samples (default: 5)"
    )

    args = parser.parse_args()

    if args.samples < 0:
        parser.error("--samples must be >= 0")

    inspect_dataset(args.file, args.samples)


if __name__ == "__main__":
    main()
