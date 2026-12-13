#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Strict native Hekmat tokenizer benchmark.

- Loads ONLY <model_dir>/hekmat.htok with HekmatTokenizer.from_file().
- Measures raw and normalized byte-exact round trips separately.
- Uses encode_with_offsets() for token/word/sentence metrics.
- Uses decode_bytes() for exact byte comparisons (not decode(errors="replace")).
- --max-rows is a limit per dataset across ALL its Parquet files.
- Default workers=1 to avoid cross-job CPU contention in speed measurements.

Install:
    pip install pandas pyarrow
    # hekmat_tokenizer must be installed in this Python environment.

Examples:
    python benchmark_hekmat_final.py
    python benchmark_hekmat_final.py --workers 1
    python benchmark_hekmat_final.py --max-rows 1000
    python benchmark_hekmat_final.py --datasets-filter culturax_persian naab_persian
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as pq

from hekmat_tokenizer import HekmatTokenizer, Normalization, normalize


DEFAULT_MODELS = Path(
    r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\tokenizer_dataset\models"
)
DEFAULT_DATASETS = Path(
    r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\TOKENIZER_BENCHMARK_DATASET"
)
DEFAULT_OUTPUT = Path("hekmat_benchmark_final_results")
DEFAULT_BATCH_SIZE = 16000

WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟۔…])\s+|\n+")
TEXT_COLUMN_CANDIDATES = (
    "text", "content", "document", "sentence", "body", "raw_content"
)


def safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    return str(value)


def find_text_column(schema_names: list[str], requested: str | None) -> str:
    if requested:
        if requested not in schema_names:
            raise ValueError(
                f"Text column {requested!r} not found. Available: {schema_names}"
            )
        return requested

    lower_map = {name.lower(): name for name in schema_names}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in lower_map:
            return lower_map[candidate]

    raise ValueError(
        "Cannot infer text column; pass --text-column. "
        f"Available columns: {schema_names}"
    )


def parquet_text_batches(
    parquet_path: Path,
    text_column: str | None,
    batch_size: int,
    max_rows: int | None,
) -> Iterable[list[str]]:
    """Yield non-empty text batches; max_rows applies to this file invocation."""
    parquet_file = pq.ParquetFile(parquet_path)
    column = find_text_column(parquet_file.schema.names, text_column)
    emitted = 0

    for record_batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=[column],
        use_threads=True,
    ):
        texts: list[str] = []
        for value in record_batch.column(0).to_pylist():
            if isinstance(value, str) and value.strip():
                texts.append(value)
                emitted += 1
                if max_rows is not None and emitted >= max_rows:
                    break

        if texts:
            yield texts

        if max_rows is not None and emitted >= max_rows:
            return


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in WORD_RE.finditer(text)]


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence character spans; offsets remain aligned with the original str."""
    spans: list[tuple[int, int]] = []
    start = 0

    for match in SENTENCE_SPLIT_RE.finditer(text):
        left, right = start, match.start()
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if right > left:
            spans.append((left, right))
        start = match.end()

    left, right = start, len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if right > left:
        spans.append((left, right))

    return spans or ([(0, len(text))] if text.strip() else [])


def unpack_offsets(raw: Any) -> list[tuple[int, int, int]]:
    """
    Hekmat API documents encode_with_offsets() as:
    (token_id, start, end). For str input, offsets are character positions.
    """
    result: list[tuple[int, int, int]] = []
    for item in raw:
        if len(item) < 3:
            raise ValueError(f"Malformed offset item: {item!r}")
        token_id, start, end = int(item[0]), int(item[1]), int(item[2])
        if start < 0 or end < start:
            raise ValueError(f"Invalid token offset: {item!r}")
        result.append((token_id, start, end))
    return result


def count_overlap(
    spans: list[tuple[int, int]],
    token_spans: list[tuple[int, int]],
) -> list[int]:
    """Count non-empty token offsets overlapping each span."""
    result: list[int] = []
    j = 0

    for span_start, span_end in spans:
        while j < len(token_spans) and token_spans[j][1] <= span_start:
            j += 1

        k = j
        count = 0
        while k < len(token_spans) and token_spans[k][0] < span_end:
            if token_spans[k][1] > span_start:
                count += 1
            k += 1

        result.append(count)

    return result


def get_normalized_text(tok: HekmatTokenizer, text: str) -> str:
    """
    Apply the tokenizer's declared normalization configuration using the
    documented module-level normalize() function.
    """
    flags = tok.normalization
    if flags is None:
        flags = Normalization.NONE

    return normalize(
        text,
        flags=flags,
        zwnj_lexicon=tok.zwnj_lexicon,
    )


def find_unk_id(tok: HekmatTokenizer) -> int | None:
    candidates = ["<|unk|>", "[UNK]", "<unk>"]
    try:
        candidates = list(tok.special_tokens) + candidates
    except Exception:
        pass

    for token in candidates:
        try:
            value = tok.token_to_id(token)
            if value is not None and int(value) >= 0:
                return int(value)
        except Exception:
            continue

    return None


def run_job(task: dict[str, Any]) -> dict[str, Any]:
    tokenizer_dir = Path(task["tokenizer_path"])
    dataset_name = task["dataset_name"]
    parquet_files = [Path(p) for p in task["parquet_files"]]
    output_dir = Path(task["output_dir"])
    text_column = task["text_column"]
    batch_size = int(task["batch_size"])
    max_rows = task["max_rows"]

    model_file = tokenizer_dir / "hekmat.htok"
    if not model_file.is_file():
        raise FileNotFoundError(f"Native Hekmat model not found: {model_file}")

    print(f"[START] {tokenizer_dir.name} x {dataset_name}", flush=True)

    # Strict native load: no from_pretrained(), tokenizer.json, or HF fallback.
    tok = HekmatTokenizer.from_file(str(model_file))
    vocab_size = int(tok.get_vocab_size())
    unk_id = find_unk_id(tok)

    docs = total_tokens = total_words = 0
    total_chars = total_nonspace_chars = total_utf8_bytes = 0
    total_sentences = total_unk = 0
    unique_ids: set[int] = set()
    token_freq: Counter[int] = Counter()

    aligned_words = fragmented_words = total_word_pieces = 0
    sentence_token_total = 0
    aligned_sentence_count = 0

    encode_seconds = offset_seconds = decode_seconds = 0.0
    offset_id_mismatch_docs = 0
    raw_exact_docs = normalized_exact_docs = 0
    roundtrip_docs_checked = 0
    raw_mismatch_examples: list[dict[str, str]] = []
    normalized_mismatch_examples: list[dict[str, str]] = []

    documents_per_file: dict[str, int] = {}
    bytes_per_file: dict[str, int] = {}

    for parquet_path in parquet_files:
        file_docs = 0
        file_bytes = 0

        # Correct global row limit across all files in this dataset.
        remaining = None if max_rows is None else max_rows - docs
        if remaining is not None and remaining <= 0:
            break

        for texts in parquet_text_batches(
            parquet_path,
            text_column,
            batch_size,
            remaining,
        ):
            for text in texts:
                docs += 1
                file_docs += 1

                raw_bytes = text.encode("utf-8")
                file_bytes += len(raw_bytes)
                normalized_text = get_normalized_text(tok, text)
                normalized_bytes = normalized_text.encode("utf-8")

                words = word_spans(text)
                sentences = sentence_spans(text)

                # Offset generation is timed separately. It is not mixed into
                # encode() throughput because offsets add extra work.
                t0 = time.perf_counter()
                offsets = unpack_offsets(tok.encode_with_offsets(text))
                offset_seconds += time.perf_counter() - t0

                offset_ids = [token_id for token_id, _, _ in offsets]
                token_spans = [
                    (start, end)
                    for _, start, end in offsets
                    if end > start
                ]

                # Measure the ordinary encode() API independently.
                t0 = time.perf_counter()
                ids = [int(x) for x in tok.encode(text)]
                encode_seconds += time.perf_counter() - t0

                if offsets and offset_ids != ids:
                    offset_id_mismatch_docs += 1

                n_tokens = len(ids)
                total_tokens += n_tokens
                total_words += len(words)
                total_chars += len(text)
                total_nonspace_chars += sum(not ch.isspace() for ch in text)
                total_utf8_bytes += len(raw_bytes)
                total_sentences += len(sentences)

                unique_ids.update(ids)
                token_freq.update(ids)

                if unk_id is not None:
                    total_unk += sum(token_id == unk_id for token_id in ids)

                if token_spans:
                    piece_counts = count_overlap(words, token_spans)
                    aligned_words += len(piece_counts)
                    total_word_pieces += sum(piece_counts)
                    fragmented_words += sum(count > 1 for count in piece_counts)

                    per_sentence = count_overlap(sentences, token_spans)
                    sentence_token_total += sum(per_sentence)
                    aligned_sentence_count += len(per_sentence)

                # Byte-exact decoding avoids decode(errors="replace"), which can
                # conceal invalid UTF-8 byte sequences by inserting replacement chars.
                t0 = time.perf_counter()
                decoded_bytes = bytes(tok.decode_bytes(ids))
                decode_seconds += time.perf_counter() - t0

                roundtrip_docs_checked += 1
                raw_ok = decoded_bytes == raw_bytes
                normalized_ok = decoded_bytes == normalized_bytes

                raw_exact_docs += int(raw_ok)
                normalized_exact_docs += int(normalized_ok)

                if not raw_ok and len(raw_mismatch_examples) < 10:
                    raw_mismatch_examples.append({
                        "input_preview": repr(text[:240]),
                        "decoded_preview": repr(
                            decoded_bytes.decode("utf-8", errors="replace")[:240]
                        ),
                    })

                if not normalized_ok and len(normalized_mismatch_examples) < 10:
                    normalized_mismatch_examples.append({
                        "normalized_preview": repr(normalized_text[:240]),
                        "decoded_preview": repr(
                            decoded_bytes.decode("utf-8", errors="replace")[:240]
                        ),
                    })

            if docs and docs % 50000 == 0:
                print(
                    f"[PROGRESS] {tokenizer_dir.name} x {dataset_name}: "
                    f"{docs:,} documents",
                    flush=True,
                )

        documents_per_file[parquet_path.name] = file_docs
        bytes_per_file[parquet_path.name] = file_bytes

    result = {
        "tokenizer": tokenizer_dir.name,
        "tokenizer_path": str(tokenizer_dir),
        "model_file": str(model_file),
        "model_format": "hekmat_native_htok",
        "loader": "HekmatTokenizer.from_file",
        "dataset": dataset_name,
        "documents": docs,
        "parquet_files": len(documents_per_file),
        "documents_per_file": documents_per_file,
        "bytes_per_file": bytes_per_file,
        "vocab_size": vocab_size,
        "normalization_flags": int(tok.normalization or 0),
        "pretokenizer": str(tok.pretokenizer),
        "zwnj_lexicon_present": tok.zwnj_lexicon is not None,

        "tokens": total_tokens,
        "words": total_words,
        "characters_including_whitespace": total_chars,
        "non_whitespace_characters": total_nonspace_chars,
        "utf8_bytes": total_utf8_bytes,

        "tokens_per_word": safe_div(total_tokens, total_words),
        "tokens_per_nonspace_character": safe_div(
            total_tokens, total_nonspace_chars
        ),
        "bytes_per_token": safe_div(total_utf8_bytes, total_tokens),
        "tokens_per_kb": safe_div(total_tokens * 1024, total_utf8_bytes),

        "unknown_token_status": (
            "measured" if unk_id is not None
            else "no_unk_token_configured_or_detectable"
        ),
        "unknown_token_id": unk_id,
        "unknown_token_count": total_unk if unk_id is not None else None,
        "unknown_token_rate": (
            safe_div(total_unk, total_tokens) if unk_id is not None else None
        ),

        "unique_token_ids_used": len(unique_ids),
        "vocabulary_utilization": safe_div(len(unique_ids), vocab_size),
        "average_tokens_per_sentence": safe_div(
            sentence_token_total, aligned_sentence_count
        ),
        "sentence_count": total_sentences,
        "sentences_with_offset_alignment": aligned_sentence_count,

        "words_with_offset_alignment": aligned_words,
        "fragmented_word_count": fragmented_words,
        "fragmented_word_rate": safe_div(fragmented_words, aligned_words),
        "average_pieces_per_aligned_word": safe_div(
            total_word_pieces, aligned_words
        ),

        # Raw exactness tests whether the tokenizer preserves the original bytes.
        "raw_roundtrip_exact_documents": raw_exact_docs,
        "raw_roundtrip_exact_rate": safe_div(
            raw_exact_docs, roundtrip_docs_checked
        ),
        # Normalized exactness tests whether decode(encode(text)) equals the
        # documented output of normalize(text, tokenizer.normalization).
        "normalized_roundtrip_exact_documents": normalized_exact_docs,
        "normalized_roundtrip_exact_rate": safe_div(
            normalized_exact_docs, roundtrip_docs_checked
        ),
        "roundtrip_documents_checked": roundtrip_docs_checked,
        "raw_roundtrip_mismatch_examples": raw_mismatch_examples,
        "normalized_roundtrip_mismatch_examples": normalized_mismatch_examples,

        # encode_MB_per_second measures ordinary tok.encode() only.
        # Offset generation is reported separately and is not mixed into it.
        "encode_seconds": encode_seconds,
        "offset_encoding_seconds": offset_seconds,
        "decode_seconds": decode_seconds,
        "offset_id_mismatch_documents": offset_id_mismatch_docs,
        "encode_bytes_per_second": safe_div(total_utf8_bytes, encode_seconds),
        "encode_MB_per_second": safe_div(
            total_utf8_bytes / 1_000_000, encode_seconds
        ),
        "encode_tokens_per_second": safe_div(total_tokens, encode_seconds),
        "decode_tokens_per_second": safe_div(total_tokens, decode_seconds),
        "decode_input_bytes_per_second": safe_div(
            total_utf8_bytes, decode_seconds
        ),

        "top_20_token_ids": [
            {"token_id": int(token_id), "count": int(count)}
            for token_id, count in token_freq.most_common(20)
        ],
        "parquet_batch_size": batch_size,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_dataset = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_name)
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", tokenizer_dir.name)
    json_path = output_dir / f"{safe_model}__{safe_dataset}.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, default=json_safe)

    print(
        f"[DONE] {tokenizer_dir.name} x {dataset_name} | "
        f"docs={docs:,} tokens={total_tokens:,} "
        f"tok/word={result['tokens_per_word']:.5f} "
        f"raw_rt={result['raw_roundtrip_exact_rate']:.3%} "
        f"norm_rt={result['normalized_roundtrip_exact_rate']:.3%}",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strict native-format Hekmat tokenizer benchmark."
    )
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--datasets", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel jobs. Keep 1 for cleaner speed comparisons.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Maximum non-empty documents per dataset across all Parquet files.",
    )
    parser.add_argument("--models-filter", nargs="*", default=None)
    parser.add_argument("--datasets-filter", nargs="*", default=None)
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.workers <= 0:
        parser.error("--workers must be positive.")
    if args.max_rows is not None and args.max_rows <= 0:
        parser.error("--max-rows must be positive.")
    if not args.models.is_dir():
        parser.error(f"Models directory does not exist: {args.models}")
    if not args.datasets.is_dir():
        parser.error(f"Datasets directory does not exist: {args.datasets}")

    model_dirs = sorted(p for p in args.models.iterdir() if p.is_dir())
    dataset_dirs = sorted(p for p in args.datasets.iterdir() if p.is_dir())

    if args.models_filter:
        model_dirs = [p for p in model_dirs if p.name in args.models_filter]
    if args.datasets_filter:
        dataset_dirs = [p for p in dataset_dirs if p.name in args.datasets_filter]

    ignored_dirs = [p for p in model_dirs if not (p / "hekmat.htok").is_file()]
    for path in ignored_dirs:
        print(
            f"[SKIP] {path.name}: hekmat.htok not found "
            "(tokenizer.json is intentionally not accepted)"
        )

    model_dirs = [p for p in model_dirs if (p / "hekmat.htok").is_file()]
    if not model_dirs:
        parser.error("No native Hekmat models found (expected <model>/hekmat.htok).")

    tasks: list[dict[str, Any]] = []
    valid_dataset_count = 0

    for dataset_dir in dataset_dirs:
        parquet_files = sorted(dataset_dir.rglob("*.parquet"))
        if not parquet_files:
            print(f"[SKIP] {dataset_dir.name}: no parquet files")
            continue

        valid_dataset_count += 1
        for model_dir in model_dirs:
            tasks.append({
                "tokenizer_path": str(model_dir),
                "dataset_name": dataset_dir.name,
                "parquet_files": [str(p) for p in parquet_files],
                "output_dir": str(args.output),
                "text_column": args.text_column,
                "batch_size": args.batch_size,
                "max_rows": args.max_rows,
            })

    if not tasks:
        parser.error("No benchmark jobs found.")

    print("=" * 72)
    print("Model format : native Hekmat .htok ONLY")
    print("Loader       : HekmatTokenizer.from_file")
    print(f"Tokenizers   : {len(model_dirs)}")
    print(f"Datasets     : {valid_dataset_count}")
    print(f"Jobs         : {len(tasks)}")
    print(f"Workers      : {args.workers}")
    print(f"Batch size   : {args.batch_size:,}")
    print(f"Max rows     : {args.max_rows if args.max_rows is not None else 'all'}")
    print("=" * 72)

    args.output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    if args.workers == 1:
        for task in tasks:
            try:
                results.append(run_job(task))
            except Exception as exc:
                failure = {
                    "tokenizer": Path(task["tokenizer_path"]).name,
                    "dataset": task["dataset_name"],
                    "error": repr(exc),
                }
                failures.append(failure)
                print(
                    f"[ERROR] {failure['tokenizer']} x {failure['dataset']}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_task = {
                executor.submit(run_job, task): task for task in tasks
            }
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    failure = {
                        "tokenizer": Path(task["tokenizer_path"]).name,
                        "dataset": task["dataset_name"],
                        "error": repr(exc),
                    }
                    failures.append(failure)
                    print(
                        f"[ERROR] {failure['tokenizer']} x {failure['dataset']}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    results.sort(key=lambda item: (item["dataset"], item["tokenizer"]))
    failures.sort(key=lambda item: (item["dataset"], item["tokenizer"]))

    if results:
        flat = [
            {
                key: value
                for key, value in item.items()
                if key not in (
                    "documents_per_file",
                    "bytes_per_file",
                    "top_20_token_ids",
                    "raw_roundtrip_mismatch_examples",
                    "normalized_roundtrip_mismatch_examples",
                )
            }
            for item in results
        ]
        pd.DataFrame(flat).to_csv(
            args.output / "benchmark_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

    with (args.output / "benchmark_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {"results": results, "failures": failures},
            file,
            ensure_ascii=False,
            indent=2,
            default=json_safe,
        )

    print("\n" + "=" * 72)
    print("BENCHMARK FINISHED")
    print(f"Successful jobs : {len(results)}")
    print(f"Failed jobs     : {len(failures)}")
    print(f"Output          : {args.output.resolve()}")
    print("=" * 72)

    return 0 if results and not failures else 1


if __name__ == "__main__":
    # Required for Windows process spawning.
    raise SystemExit(main())
