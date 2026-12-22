"""
Hekmat Tokenizer - Dataset Tokenization & Statistical Analysis.

Inputs:
    1. Native Hekmat tokenizer (.htok)
    2. UTF-8 text corpus (.txt)

Outputs:
    JSON report containing dataset statistics, token statistics,
    sequence length distribution, vocabulary coverage and top tokens.

Example (PowerShell):

python analyze_dataset_tokenization.py `
  --tokenizer "models\zoomit_persian_8k\hekmat.htok" `
  --corpus "corpus\naab_persian_corpus_benchmark.txt" `
  --limit 0 `
  --top-k 100 `
  --output "reports\zoomit_persian_8k_dataset_analysis.json"
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import traceback

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hekmat_tokenizer import HekmatTokenizer


def json_safe(value: Any) -> Any:
    """Convert Python and numpy values into JSON-compatible values."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, bytes):
        return {
            "bytes_hex": value.hex(),
            "length": len(value),
        }

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass

    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass

    return repr(value)


def read_corpus(path: Path, limit: int) -> list[str]:
    """Read a UTF-8 corpus, treating non-empty lines as samples."""

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    samples = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not samples and text.strip():
        samples = [text.strip()]

    if limit > 0:
        samples = samples[:limit]

    return samples


def calculate_percentile(
    values: list[int],
    percentile: float,
) -> float | None:
    """Calculate percentile using linear interpolation."""

    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return float(ordered[0])

    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def length_distribution(
    lengths: list[int],
) -> dict[str, int]:
    """Group samples by token count."""

    buckets = {
        "1-16": 0,
        "17-32": 0,
        "33-64": 0,
        "65-128": 0,
        "129-256": 0,
        "257-512": 0,
        "513-1024": 0,
        "1025+": 0,
    }

    for length in lengths:
        if length <= 16:
            buckets["1-16"] += 1
        elif length <= 32:
            buckets["17-32"] += 1
        elif length <= 64:
            buckets["33-64"] += 1
        elif length <= 128:
            buckets["65-128"] += 1
        elif length <= 256:
            buckets["129-256"] += 1
        elif length <= 512:
            buckets["257-512"] += 1
        elif length <= 1024:
            buckets["513-1024"] += 1
        else:
            buckets["1025+"] += 1

    return buckets


def analyze_dataset(
    tok: HekmatTokenizer,
    samples: list[str],
    top_k: int,
    tokenizer_path: Path,
    corpus_path: Path,
) -> dict[str, Any]:

    print("\n" + "=" * 70)
    print("DATASET TOKENIZATION ANALYSIS")
    print("=" * 70)

    vocab_size = len(tok)

    special_tokens = list(
        getattr(tok, "special_tokens", []) or []
    )

    normalization = getattr(
        tok, "normalization", None
    )

    pretokenizer = getattr(
        tok, "pretokenizer", None
    )

    print(f"Vocabulary size : {vocab_size:,}")
    print(f"Samples         : {len(samples):,}")
    print(f"Special tokens  : {special_tokens}")

    # ---------------------------------------------------------
    # Tokenization
    # ---------------------------------------------------------

    print("\nTokenizing dataset...")

    start_time = time.perf_counter()

    encoded = []
    token_counter = Counter()

    sample_token_lengths = []
    sample_character_lengths = []
    sample_byte_lengths = []

    total_characters = 0
    total_utf8_bytes = 0

    for index, sample in enumerate(samples, start=1):

        token_ids = list(tok.encode(sample))

        encoded.append(token_ids)

        token_counter.update(token_ids)

        sample_token_lengths.append(len(token_ids))

        char_length = len(sample)
        byte_length = len(sample.encode("utf-8"))

        sample_character_lengths.append(char_length)
        sample_byte_lengths.append(byte_length)

        total_characters += char_length
        total_utf8_bytes += byte_length

        if index % 10000 == 0:
            print(
                f"Processed {index:,}/{len(samples):,} samples"
            )

    processing_seconds = time.perf_counter() - start_time

    print(f"Tokenization completed in {processing_seconds:.3f}s")

    # ---------------------------------------------------------
    # Global statistics
    # ---------------------------------------------------------

    total_tokens = sum(sample_token_lengths)

    unique_tokens = len(token_counter)

    average_tokens = (
        total_tokens / len(samples)
        if samples else 0
    )

    average_characters = (
        total_characters / len(samples)
        if samples else 0
    )

    average_bytes = (
        total_utf8_bytes / len(samples)
        if samples else 0
    )

    chars_per_token = (
        total_characters / total_tokens
        if total_tokens else None
    )

    bytes_per_token = (
        total_utf8_bytes / total_tokens
        if total_tokens else None
    )

    tokens_per_character = (
        total_tokens / total_characters
        if total_characters else None
    )

    vocabulary_coverage = (
        unique_tokens / vocab_size * 100
        if vocab_size else 0
    )

    # ---------------------------------------------------------
    # Sequence length statistics
    # ---------------------------------------------------------

    if sample_token_lengths:

        sequence_stats = {
            "mean": statistics.mean(sample_token_lengths),
            "median": statistics.median(sample_token_lengths),
            "minimum": min(sample_token_lengths),
            "maximum": max(sample_token_lengths),
            "standard_deviation": (
                statistics.pstdev(sample_token_lengths)
            ),
            "p25": calculate_percentile(
                sample_token_lengths, 25
            ),
            "p50": calculate_percentile(
                sample_token_lengths, 50
            ),
            "p75": calculate_percentile(
                sample_token_lengths, 75
            ),
            "p90": calculate_percentile(
                sample_token_lengths, 90
            ),
            "p95": calculate_percentile(
                sample_token_lengths, 95
            ),
            "p99": calculate_percentile(
                sample_token_lengths, 99
            ),
        }

        longest_index = max(
            range(len(sample_token_lengths)),
            key=sample_token_lengths.__getitem__,
        )

        shortest_index = min(
            range(len(sample_token_lengths)),
            key=sample_token_lengths.__getitem__,
        )

    else:
        sequence_stats = {}

        longest_index = None
        shortest_index = None

    # ---------------------------------------------------------
    # Token frequency analysis
    # ---------------------------------------------------------

    print("Calculating token frequencies...")

    top_tokens = []

    for token_id, frequency in token_counter.most_common(top_k):

        try:
            display_token = tok.id_to_token(token_id)
        except Exception:
            display_token = None

        try:
            raw_token = tok.get_token_bytes(token_id)
            raw_hex = raw_token.hex()
        except Exception:
            raw_hex = None

        top_tokens.append({
            "token_id": int(token_id),
            "token": json_safe(display_token),
            "raw_bytes_hex": raw_hex,
            "frequency": int(frequency),
            "frequency_percentage": (
                frequency / total_tokens * 100
                if total_tokens else 0
            ),
        })

    # ---------------------------------------------------------
    # Special token frequencies
    # ---------------------------------------------------------

    special_token_stats = []

    for special in special_tokens:

        try:
            special_id = tok.token_to_id(special)
            frequency = token_counter.get(
                int(special_id), 0
            )

            special_token_stats.append({
                "token": str(special),
                "token_id": int(special_id),
                "frequency": frequency,
            })

        except Exception as exc:

            special_token_stats.append({
                "token": str(special),
                "error": repr(exc),
            })

    # ---------------------------------------------------------
    # Samples with longest and shortest sequences
    # ---------------------------------------------------------

    longest_sample = None
    shortest_sample = None

    if longest_index is not None:

        longest_sample = {
            "sample_index": longest_index,
            "token_count": sample_token_lengths[longest_index],
            "character_count": sample_character_lengths[longest_index],
            "preview": samples[longest_index][:500],
        }

        shortest_sample = {
            "sample_index": shortest_index,
            "token_count": sample_token_lengths[shortest_index],
            "character_count": sample_character_lengths[shortest_index],
            "preview": samples[shortest_index][:500],
        }

    # ---------------------------------------------------------
    # Length distribution
    # ---------------------------------------------------------

    distribution = length_distribution(
        sample_token_lengths
    )

    distribution_percentages = {
        bucket: (
            count / len(samples) * 100
            if samples else 0
        )
        for bucket, count in distribution.items()
    }

    # ---------------------------------------------------------
    # Report
    # ---------------------------------------------------------

    report = {

        "metadata": {
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "tokenizer_file": str(
                tokenizer_path.resolve()
            ),

            "corpus_file": str(
                corpus_path.resolve()
            ),

            "tokenizer_type": "Hekmat HTOK",

            "vocab_size": vocab_size,

            "pretokenizer": str(pretokenizer),

            "normalization": str(normalization),

            "special_tokens": special_tokens,
        },

        "dataset": {

            "sample_count": len(samples),

            "total_characters": total_characters,

            "total_utf8_bytes": total_utf8_bytes,

            "average_characters_per_sample": (
                average_characters
            ),

            "average_bytes_per_sample": average_bytes,

        },

        "token_statistics": {

            "total_tokens": total_tokens,

            "unique_tokens": unique_tokens,

            "unused_vocabulary_tokens": (
                vocab_size - unique_tokens
            ),

            "vocabulary_coverage_percentage": (
                vocabulary_coverage
            ),

            "average_tokens_per_sample": (
                average_tokens
            ),

            "characters_per_token": chars_per_token,

            "utf8_bytes_per_token": bytes_per_token,

            "tokens_per_character": tokens_per_character,

            "token_frequency": {
                "top_k": top_k,
                "top_tokens": top_tokens,
            },

            "special_token_frequency": (
                special_token_stats
            ),

        },

        "sequence_length_statistics": sequence_stats,

        "sequence_length_distribution": {

            "sample_counts": distribution,

            "sample_percentages": (
                distribution_percentages
            ),

        },

        "extreme_samples": {

            "longest": longest_sample,

            "shortest": shortest_sample,

        },

        "processing": {

            "processing_seconds": processing_seconds,

            "samples_per_second": (
                len(samples) / processing_seconds
                if processing_seconds else 0
            ),

            "tokens_per_second": (
                total_tokens / processing_seconds
                if processing_seconds else 0
            ),

            "characters_per_second": (
                total_characters / processing_seconds
                if processing_seconds else 0
            ),

        },

        "environment": {

            "python": sys.version,

            "platform": platform.platform(),

            "machine": platform.machine(),

            "processor": platform.processor(),

        },

    }

    return report


def print_summary(report: dict[str, Any]) -> None:

    dataset = report["dataset"]

    tokens = report["token_statistics"]

    sequence = report["sequence_length_statistics"]

    processing = report["processing"]

    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)

    print("\nDATASET")
    print("-" * 50)

    print(f"Samples              : {dataset['sample_count']:,}")
    print(f"Total characters     : {dataset['total_characters']:,}")
    print(f"Total UTF-8 bytes    : {dataset['total_utf8_bytes']:,}")

    print("\nTOKENS")
    print("-" * 50)

    print(f"Total tokens         : {tokens['total_tokens']:,}")
    print(f"Unique tokens        : {tokens['unique_tokens']:,}")
    print(f"Vocabulary coverage  : {tokens['vocabulary_coverage_percentage']:.2f}%")
    print(f"Average tokens/sample: {tokens['average_tokens_per_sample']:.2f}")

    print("\nSEQUENCE LENGTH")
    print("-" * 50)

    if sequence:
        print(f"Minimum              : {sequence['minimum']}")
        print(f"Maximum              : {sequence['maximum']}")
        print(f"Mean                 : {sequence['mean']:.2f}")
        print(f"Median               : {sequence['median']:.2f}")
        print(f"Standard deviation   : {sequence['standard_deviation']:.2f}")
        print(f"P95                  : {sequence['p95']:.2f}")
        print(f"P99                  : {sequence['p99']:.2f}")

    print("\nPERFORMANCE")
    print("-" * 50)

    print(f"Processing time      : {processing['processing_seconds']:.3f}s")
    print(f"Samples/sec          : {processing['samples_per_second']:.2f}")
    print(f"Tokens/sec           : {processing['tokens_per_second']:.2f}")

    print("\nTOP 10 TOKENS")
    print("-" * 50)

    for item in tokens["token_frequency"]["top_tokens"][:10]:

        print(
            f"ID={item['token_id']:>6} | "
            f"Freq={item['frequency']:>10,} | "
            f"Token={item['token']!r}"
        )


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Analyze a text dataset using a native "
            "Hekmat HTOK tokenizer."
        )
    )

    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Path to native .htok tokenizer file.",
    )

    parser.add_argument(
        "--corpus",
        required=True,
        help="Path to UTF-8 .txt dataset.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of non-empty lines. 0 means all.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Number of most frequent tokens in report.",
    )

    parser.add_argument(
        "--output",
        default="dataset_tokenization_analysis.json",
        help="Output JSON report path.",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be >= 0")

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")

    tokenizer_path = Path(args.tokenizer)
    corpus_path = Path(args.corpus)
    output_path = Path(args.output)

    if not tokenizer_path.is_file():
        parser.error(
            f"Tokenizer file not found: {tokenizer_path}"
        )

    if not corpus_path.is_file():
        parser.error(
            f"Corpus file not found: {corpus_path}"
        )

    print("=" * 70)
    print("HEKMAT TOKENIZER - DATASET ANALYSIS")
    print("=" * 70)

    # ---------------------------------------------------------
    # Load tokenizer
    # ---------------------------------------------------------

    print(f"\nLoading tokenizer: {tokenizer_path}")

    load_start = time.perf_counter()

    try:
        tok = HekmatTokenizer.from_file(
            str(tokenizer_path)
        )
    except Exception as exc:
        print(f"ERROR: Could not load tokenizer: {exc}")
        traceback.print_exc()
        return 1

    load_seconds = time.perf_counter() - load_start

    print(f"Tokenizer loaded in {load_seconds:.4f}s")
    print(f"Vocabulary size: {len(tok):,}")

    # ---------------------------------------------------------
    # Read dataset
    # ---------------------------------------------------------

    print(f"\nReading corpus: {corpus_path}")

    try:
        samples = read_corpus(
            corpus_path,
            args.limit,
        )
    except Exception as exc:
        print(f"ERROR: Could not read corpus: {exc}")
        return 1

    if not samples:
        print("ERROR: Corpus contains no usable text samples.")
        return 1

    print(f"Loaded samples: {len(samples):,}")

    # ---------------------------------------------------------
    # Analyze dataset
    # ---------------------------------------------------------

    try:
        report = analyze_dataset(
            tok=tok,
            samples=samples,
            top_k=args.top_k,
            tokenizer_path=tokenizer_path,
            corpus_path=corpus_path,
        )

        report["metadata"]["tokenizer_load_seconds"] = (
            load_seconds
        )

        print_summary(report)

    except Exception as exc:
        print(f"\nERROR: Analysis failed: {exc}")
        traceback.print_exc()
        return 1

    # ---------------------------------------------------------
    # Save report
    # ---------------------------------------------------------

    try:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            json.dumps(
                json_safe(report),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    except Exception as exc:
        print(f"ERROR: Could not save report: {exc}")
        return 1

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Report saved: {output_path.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
