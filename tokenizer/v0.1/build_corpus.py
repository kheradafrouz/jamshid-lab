import argparse
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm


def format_size(size):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def build_corpus(
    root: Path,
    output: Path,
    batch_size: int = 4096,
):

    if root.is_file() and root.suffix.lower() == ".parquet":
        parquet_files = [root]
    elif root.is_dir():
        parquet_files = sorted(root.rglob("*.parquet"))
    else:
        raise ValueError(f"Invalid input path: {root}")

    total_rows = 0
    total_chars = 0
    total_batches = 0

    failed_files = []

    print(f"Found {len(parquet_files)} parquet files.")
    print(f"Batch size: {batch_size:,}")

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open(
        "w",
        encoding="utf-8",
        newline="\n",
        buffering=1024 * 1024
    ) as out:

        for file in tqdm(
            parquet_files,
            desc="Processing Parquet files",
            unit="file"
        ):

            try:

                parquet_file = pq.ParquetFile(file)

                if "text" not in parquet_file.schema_arrow.names:
                    print(f"\nSkipping (no text column): {file}")
                    continue

                for batch in parquet_file.iter_batches(
                    batch_size=batch_size,
                    columns=["text"],
                    use_threads=True
                ):

                    texts = batch.column("text").to_pylist()

                    for text in texts:

                        if text is None:
                            continue

                        text = text.strip()

                        if not text:
                            continue

                        out.write(text)
                        out.write("\n\n")

                        total_rows += 1
                        total_chars += len(text)

                    total_batches += 1

            except Exception as e:

                failed_files.append((file, str(e)))
                print(f"\nError in {file}: {e}")

    print("\n" + "=" * 60)
    print("CORPUS REPORT")
    print("=" * 60)

    print(f"Parquet files found : {len(parquet_files):,}")
    print(f"Documents processed: {total_rows:,}")
    print(f"Total characters    : {total_chars:,}")
    print(f"Batches processed   : {total_batches:,}")

    print(f"Output file         : {output}")
    print(f"Output size         : {format_size(output.stat().st_size)}")

    print(f"Failed files        : {len(failed_files):,}")

    if failed_files:

        print("\nFAILED FILES")
        print("-" * 60)

        for file, error in failed_files:
            print(f"\nFile: {file}")
            print(f"Error: {error}")

    print("\nCorpus generation completed.")


def main():

    parser = argparse.ArgumentParser(
        description="Build a large text corpus from Parquet files."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input directory containing Parquet files."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output corpus file. Defaults to INPUT/corpus.txt."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Number of rows per batch. Default: 4096."
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero")

    root = args.input.resolve()

    if not root.exists() or not (root.is_file() or root.is_dir()):
        parser.error(f"Input path does not exist: {root}")

    output = (
        args.output.resolve()
        if args.output
        else root / "corpus.txt"
    )

    if output.suffix.lower() == ".parquet":
        parser.error("Output must not be a Parquet file.")

    if output == root or root in output.parents:
        # Output is a text file, so it cannot be a Parquet input.
        pass

    build_corpus(
        root=root,
        output=output,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()
