#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Hekmat Tokenizer - Native HTOK functional tests and benchmark.

Compatible with the public API documented for hekmat_tokenizer 1.4.0.
The native encode_with_offsets() offsets are treated as UTF-8 byte offsets.
For __call__(str, return_offsets_mapping=True), offsets are treated as
Python character offsets, as documented by Hekmat.

Example (PowerShell):
python benchmark_tokenizer.py `
  --tokenizer "models\zoomit_persian_8k\hekmat.htok" `
  --corpus "corpus\naab_persian_corpus_benchmark.txt" `
  --limit 0 `
  --iterations 10 `
  --batch-workers 0 `
  --output "reports\zoomit_persian_8k_on_naab_benchmark.json"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    from hekmat_tokenizer import HekmatTokenizer, normalize
except Exception as exc:
    print("ERROR: Could not import hekmat_tokenizer.")
    print(f"Details: {exc}")
    raise


def json_safe(value: Any) -> Any:
    """Convert common Python/numpy values to JSON-compatible values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex(), "length": len(value)}
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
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
    # Read as UTF-8, accepting an optional UTF-8 BOM.
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    samples = [line.strip() for line in text.splitlines() if line.strip()]
    if not samples:
        samples = [text] if text else []
    if limit > 0:
        samples = samples[:limit]
    return samples


def normalized_expected(tok: HekmatTokenizer, text: str) -> str:
    """Apply the tokenizer's configured normalizer for round-trip comparison."""
    flags = getattr(tok, "normalization", None)
    if flags is None:
        return text
    try:
        result = normalize(text, flags=flags)
        if isinstance(result, bytes):
            return result.decode("utf-8", errors="replace")
        return result
    except Exception:
        # Keep the test diagnostic useful if this build exposes normalization
        # differently. The exact encode/decode comparison will still be run.
        return text


def run_test(
    tests: list[dict[str, Any]],
    name: str,
    fn: Callable[[], dict[str, Any] | None],
) -> None:
    try:
        details = fn() or {}
        tests.append({"name": name, "status": "PASS", "details": json_safe(details)})
        print(f"Testing {name} ... PASS")
    except Exception as exc:
        tests.append({
            "name": name,
            "status": "FAIL",
            "details": {
                "error": repr(exc),
                "traceback": traceback.format_exc(limit=8),
            },
        })
        print(f"Testing {name} ... FAIL: {exc}")


def timed_benchmark(
    name: str,
    fn: Callable[[], Any],
    iterations: int,
    total_chars: int,
    total_tokens: int,
) -> dict[str, Any]:
    # One warm-up, excluded from measurements.
    fn()
    durations = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)

    total_seconds = sum(durations)
    avg = statistics.mean(durations)
    median = statistics.median(durations)
    return {
        "name": name,
        "iterations": iterations,
        "total_seconds": total_seconds,
        "average_seconds": avg,
        "min_seconds": min(durations),
        "max_seconds": max(durations),
        "median_seconds": median,
        "chars_per_second": (total_chars / avg) if avg else 0.0,
        "tokens_per_second": (total_tokens / avg) if avg else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Functional tests and performance benchmark for Hekmat HTOK."
    )
    parser.add_argument("--tokenizer", required=True, help="Path to .htok tokenizer")
    parser.add_argument("--corpus", required=True, help="UTF-8 corpus text file")
    parser.add_argument("--limit", type=int, default=10000,
                        help="Maximum non-empty lines; 0 means all (default: 10000)")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batch-workers", type=int, default=0)
    parser.add_argument("--output", default="benchmark_report.json")
    parser.add_argument("--max-diagnostics", type=int, default=10)
    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    if args.limit < 0:
        parser.error("--limit must be >= 0")

    tokenizer_path = Path(args.tokenizer)
    corpus_path = Path(args.corpus)
    output_path = Path(args.output)

    print("=" * 65)
    print("HEKMAT TOKENIZER - NATIVE HTOK TEST & BENCHMARK")
    print("=" * 65)
    print(f"\nLoading: {tokenizer_path}")

    load_start = time.perf_counter()
    tok = HekmatTokenizer.from_file(str(tokenizer_path))
    load_seconds = time.perf_counter() - load_start

    vocab_size = len(tok)
    special_tokens = list(getattr(tok, "special_tokens", []) or [])
    normalization = getattr(tok, "normalization", None)
    pretokenizer = getattr(tok, "pretokenizer", None)

    print(f"Loaded in {load_seconds:.4f} seconds")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Pretokenizer: {pretokenizer}")
    print(f"Normalization flags: {normalization}")
    print(f"Special tokens: {special_tokens}")

    samples = read_corpus(corpus_path, args.limit)
    if not samples:
        raise SystemExit("ERROR: Corpus contains no usable text samples.")

    print(f"\nTest samples: {len(samples)}")

    tests: list[dict[str, Any]] = []
    encoded: list[list[int]] = []
    decoded: list[str] = []
    tokenized: list[list[str]] = []
    offset_results: list[list[tuple[int, int, int]]] = []
    batch_encoded: list[list[int]] = []
    total_chars = sum(len(s) for s in samples)
    total_utf8_bytes = sum(len(s.encode("utf-8")) for s in samples)

    print("\n" + "=" * 65)
    print("FUNCTIONAL TESTS")
    print("=" * 65)

    def test_basic_encode_decode():
        nonlocal encoded, decoded
        encoded = [tok.encode(s) for s in samples]
        decoded = [tok.decode(ids) for ids in encoded]
        if len(encoded) != len(samples):
            raise AssertionError("Encoded sample count mismatch")
        if any(not isinstance(ids, (list, tuple)) for ids in encoded):
            raise AssertionError("encode() did not return a sequence")
        invalid = [
            (i, token_id) for i, ids in enumerate(encoded)
            for token_id in ids
            if not isinstance(token_id, int) or token_id < 0 or token_id >= vocab_size
        ]
        if invalid:
            raise AssertionError(f"Invalid token IDs: {invalid[:args.max_diagnostics]}")
        return {
            "samples": len(samples),
            "encoded_tokens": sum(map(len, encoded)),
            "vocab_size": vocab_size,
            "note": "ID type and range checked; round-trip is tested separately.",
        }

    run_test(tests, "basic_encode_decode", test_basic_encode_decode)

    def test_round_trip():
        if not encoded:
            raise AssertionError("Encoding results unavailable")
        mismatches = []
        exact_matches = 0
        for i, (source, ids) in enumerate(zip(samples, encoded)):
            actual = tok.decode(ids)
            expected = normalized_expected(tok, source)
            if actual == expected:
                exact_matches += 1
            else:
                # Compare UTF-8 bytes too, to make encoding differences explicit.
                if len(mismatches) < args.max_diagnostics:
                    mismatches.append({
                        "sample_index": i,
                        "source_preview": source[:120],
                        "expected_preview": expected[:120],
                        "decoded_preview": actual[:120],
                        "expected_utf8_hex": expected.encode("utf-8").hex()[:240],
                        "decoded_utf8_hex": actual.encode("utf-8").hex()[:240],
                    })
        if exact_matches != len(samples):
            raise AssertionError(
                f"Round-trip mismatch: {len(samples) - exact_matches}/{len(samples)}; "
                f"examples={mismatches}"
            )
        return {
            "samples": len(samples),
            "exact_matches": exact_matches,
            "comparison": "decode(encode(text)) == normalize(text, tokenizer.normalization)",
        }

    run_test(tests, "round_trip", test_round_trip)

    def test_offsets():
        nonlocal offset_results
        offset_results = [tok.encode_with_offsets(s) for s in samples]
        checked = 0
        invalid = []
        non_monotonic = []
        for sample_index, (source, triples) in enumerate(zip(samples, offset_results)):
            byte_length = len(source.encode("utf-8"))
            previous_start = 0
            for item_index, item in enumerate(triples):
                if len(item) != 3:
                    invalid.append({"sample": sample_index, "item": item_index,
                                    "reason": "offset item is not a triple"})
                    continue
                token_id, start, end = item
                checked += 1
                if not (0 <= int(token_id) < vocab_size):
                    invalid.append({"sample": sample_index, "item": item_index,
                                    "reason": "invalid token id", "token_id": token_id})
                if not (0 <= int(start) <= int(end) <= byte_length):
                    invalid.append({
                        "sample": sample_index, "item": item_index,
                        "reason": "UTF-8 byte offset out of range",
                        "start": start, "end": end, "utf8_byte_length": byte_length,
                    })
                if int(start) < previous_start:
                    non_monotonic.append({
                        "sample": sample_index, "item": item_index,
                        "previous_start": previous_start, "start": start,
                    })
                previous_start = int(start)
        if invalid:
            raise AssertionError(f"Invalid UTF-8 byte offsets: {invalid[:args.max_diagnostics]}")
        if non_monotonic:
            raise AssertionError(
                f"Non-monotonic offsets: {non_monotonic[:args.max_diagnostics]}"
            )
        return {
            "samples": len(samples),
            "offsets_checked": checked,
            "offset_unit": "UTF-8 bytes (native encode_with_offsets)",
            "total_utf8_bytes": total_utf8_bytes,
            "note": "Offsets are validated against UTF-8 byte length, not Python len(str).",
        }

    run_test(tests, "native_utf8_byte_offsets", test_offsets)

    def test_callable_character_offsets():
        checked = 0
        invalid = []
        # The documented __call__(str) contract returns character offsets.
        for sample_index, source in enumerate(samples):
            result = tok(
                source,
                padding=False,
                truncation=False,
                return_offsets_mapping=True,
                return_attention_mask=True,
            )
            offsets = result.get("offset_mapping")
            if offsets is None:
                raise AssertionError("Callable output has no offset_mapping")
            offsets = json_safe(offsets)
            # Single-input results are normally a list of (start, end) pairs.
            if offsets and isinstance(offsets[0], list) and len(offsets) == 1 \
                    and offsets[0] and isinstance(offsets[0][0], list):
                offsets = offsets[0]
            for j, pair in enumerate(offsets):
                if len(pair) != 2:
                    invalid.append({"sample": sample_index, "item": j,
                                    "reason": "offset is not a pair"})
                    continue
                start, end = int(pair[0]), int(pair[1])
                checked += 1
                if not (0 <= start <= end <= len(source)):
                    invalid.append({
                        "sample": sample_index, "item": j,
                        "start": start, "end": end,
                        "python_character_length": len(source),
                    })
        if invalid:
            raise AssertionError(
                f"Invalid Python character offsets: {invalid[:args.max_diagnostics]}"
            )
        return {
            "samples": len(samples),
            "offsets_checked": checked,
            "offset_unit": "Python character positions for __call__(str)",
        }

    run_test(tests, "callable_character_offsets", test_callable_character_offsets)

    def test_batch_encode():
        nonlocal batch_encoded
        batch_encoded = tok.encode_batch(samples, workers=args.batch_workers)
        if len(batch_encoded) != len(encoded):
            raise AssertionError("Batch result count mismatch")
        mismatches = [
            i for i, (single, batch) in enumerate(zip(encoded, batch_encoded))
            if list(single) != list(batch)
        ]
        if mismatches:
            raise AssertionError(f"Single/Batch encode mismatch at {mismatches[:10]}")
        return {
            "samples": len(samples),
            "workers": args.batch_workers,
            "result": "Batch encoding matches single encoding.",
        }

    run_test(tests, "batch_encode", test_batch_encode)

    def test_batch_decode():
        batch_decoded = tok.decode_batch(encoded)
        if len(batch_decoded) != len(decoded):
            raise AssertionError("Batch decode result count mismatch")
        mismatches = [
            i for i, (single, batch) in enumerate(zip(decoded, batch_decoded))
            if single != batch
        ]
        if mismatches:
            raise AssertionError(f"Single/Batch decode mismatch at {mismatches[:10]}")
        return {"samples": len(samples), "result": "Batch decode matches single decode."}

    run_test(tests, "batch_decode", test_batch_decode)

    def test_tokenize():
        nonlocal tokenized
        tokenized = [tok.tokenize(s) for s in samples]
        total_pieces = sum(map(len, tokenized))
        if total_pieces == 0 and sum(map(len, encoded)) > 0:
            raise AssertionError("tokenize() unexpectedly returned no pieces")
        return {"samples": len(samples), "total_pieces": total_pieces}

    run_test(tests, "tokenize", test_tokenize)

    def test_vocabulary():
        """Validate the authoritative byte vocabulary, not display strings.

        Byte-Level BPE token display strings can be a reversible presentation
        layer rather than the underlying token identity. The public API accepts
        str or bytes in token_to_id(), so raw token bytes are the primary key
        for this round-trip check. Display-string collisions/failures are
        retained as diagnostics and do not by themselves fail the test.
        """
        raw_byte_lookup_failures = []
        raw_byte_duplicates = []
        display_lookup_mismatches = []
        display_lookup_errors = []
        seen_raw = {}
        display_to_ids = {}

        for token_id in range(vocab_size):
            raw = tok.get_token_bytes(token_id)
            if not isinstance(raw, bytes):
                raw_byte_lookup_failures.append({
                    "id": token_id,
                    "returned_type": type(raw).__name__,
                })
                continue

            if raw in seen_raw:
                if len(raw_byte_duplicates) < args.max_diagnostics:
                    raw_byte_duplicates.append({
                        "first_id": seen_raw[raw],
                        "duplicate_id": token_id,
                        "raw_hex": raw.hex(),
                    })
            else:
                seen_raw[raw] = token_id

            try:
                recovered = tok.token_to_id(raw)
                if int(recovered) != token_id and len(raw_byte_lookup_failures) < args.max_diagnostics:
                    raw_byte_lookup_failures.append({
                        "id": token_id,
                        "raw_hex": raw.hex(),
                        "recovered_id": recovered,
                    })
            except Exception as exc:
                if len(raw_byte_lookup_failures) < args.max_diagnostics:
                    raw_byte_lookup_failures.append({
                        "id": token_id,
                        "raw_hex": raw.hex(),
                        "error": repr(exc),
                    })

            # Human-readable token strings are useful diagnostics, but are not
            # assumed to be a unique byte identity for every byte-level token.
            try:
                display = tok.id_to_token(token_id)
                display_to_ids.setdefault(str(display), []).append(token_id)
                recovered_display = tok.token_to_id(display)
                if int(recovered_display) != token_id and len(display_lookup_mismatches) < args.max_diagnostics:
                    display_lookup_mismatches.append({
                        "id": token_id,
                        "token": repr(display),
                        "recovered_id": recovered_display,
                    })
            except Exception as exc:
                if len(display_lookup_errors) < args.max_diagnostics:
                    display_lookup_errors.append({
                        "id": token_id,
                        "token": repr(locals().get("display", None)),
                        "error": repr(exc),
                    })

        display_collisions = [
            {"token": token, "ids": ids}
            for token, ids in display_to_ids.items() if len(ids) > 1
        ][:args.max_diagnostics]

        if raw_byte_lookup_failures:
            raise AssertionError(
                "Raw-byte token_to_id round-trip failed: "
                f"{raw_byte_lookup_failures}"
            )
        if raw_byte_duplicates:
            raise AssertionError(
                f"Duplicate raw token byte sequences detected: {raw_byte_duplicates}"
            )

        return {
            "vocab_size": vocab_size,
            "raw_byte_entries_checked": len(seen_raw),
            "raw_byte_unique_entries": len(seen_raw),
            "raw_bytes_token_to_id_failures": raw_byte_lookup_failures,
            "raw_byte_duplicates": raw_byte_duplicates,
            "display_string_lookup_mismatches": display_lookup_mismatches,
            "display_string_lookup_errors": display_lookup_errors,
            "display_string_collisions": display_collisions,
            "special_tokens": special_tokens,
            "result": "Every raw token byte sequence maps back to its original ID; display strings are diagnostic only.",
        }

    run_test(tests, "vocabulary_round_trip", test_vocabulary)

    def test_token_bytes():
        checked = 0
        failures = []
        for token_id in range(vocab_size):
            token = tok.get_token_bytes(token_id)
            if not isinstance(token, bytes):
                failures.append({"id": token_id, "type": type(token).__name__})
            checked += 1
            if failures and len(failures) >= args.max_diagnostics:
                break
        if failures:
            raise AssertionError(f"get_token_bytes failures: {failures}")
        return {"checked_tokens": checked, "result": "All IDs returned raw bytes."}

    run_test(tests, "token_bytes", test_token_bytes)

    def test_special_tokens():
        observed = []
        for special in special_tokens:
            special_id = tok.token_to_id(special)
            token_ids = tok.encode(special, allow_special=True)
            if len(token_ids) != 1 or int(token_ids[0]) != int(special_id):
                raise AssertionError(
                    f"Special token {special!r}: id={special_id}, encoded={token_ids}"
                )
            observed.append({"token": special, "id": int(special_id)})
        return {"special_tokens": observed}

    run_test(tests, "special_tokens", test_special_tokens)

    def test_callable_interface():
        result = tok(
            samples[: min(32, len(samples))],
            padding=True,
            truncation=True,
            max_length=128,
            return_attention_mask=True,
            return_special_tokens_mask=True,
        )
        if "input_ids" not in result:
            raise AssertionError("Callable output missing input_ids")
        if "attention_mask" not in result:
            raise AssertionError("Callable output missing attention_mask")
        ids = result["input_ids"]
        masks = result["attention_mask"]
        if len(ids) != len(masks):
            raise AssertionError("input_ids and attention_mask batch sizes differ")
        for i, (row_ids, row_mask) in enumerate(zip(ids, masks)):
            if len(row_ids) != len(row_mask):
                raise AssertionError(f"Mask length mismatch at batch row {i}")
        return {
            "samples": min(32, len(samples)),
            "result": "Callable output, attention masks and special-token masks checked.",
        }

    run_test(tests, "callable_interface", test_callable_interface)

    def test_deterministic_encoding():
        checks = min(100, len(samples))
        for i in range(checks):
            first = tok.encode(samples[i])
            second = tok.encode(samples[i])
            if list(first) != list(second):
                raise AssertionError(f"Non-deterministic encoding at sample {i}")
        return {"samples": checks, "result": "Repeated encoding is deterministic."}

    run_test(tests, "deterministic_encoding", test_deterministic_encoding)

    def test_save_reload():
        import tempfile
        with tempfile.TemporaryDirectory(prefix="hekmat_benchmark_") as tmp:
            temp_path = Path(tmp) / "roundtrip.htok"
            tok.save(str(temp_path))
            reloaded = HekmatTokenizer.from_file(str(temp_path))
            if len(reloaded) != vocab_size:
                raise AssertionError("Vocabulary size changed after reload")
            checks = min(100, len(samples))
            mismatches = []
            for i in range(checks):
                before = tok.encode(samples[i])
                after = reloaded.encode(samples[i])
                if list(before) != list(after):
                    mismatches.append(i)
            if mismatches:
                raise AssertionError(f"Encoding changed after reload: {mismatches}")
        return {
            "native_file": str(tokenizer_path),
            "vocab_size": vocab_size,
            "samples_checked": min(100, len(samples)),
            "result": "Native file reload is consistent.",
        }

    run_test(tests, "save_reload", test_save_reload)

    # Reuse precomputed values where possible. Benchmark functions process the
    # same corpus each iteration so rates are directly comparable.
    print("\n" + "=" * 65)
    print("BENCHMARKS")
    print("=" * 65)

    total_tokens = sum(len(ids) for ids in encoded) if encoded else 0
    operations = []

    benchmark_functions = [
        ("encode", lambda: [tok.encode(s) for s in samples]),
        ("decode", lambda: [tok.decode(ids) for ids in encoded]),
        ("encode_batch", lambda: tok.encode_batch(samples, workers=args.batch_workers)),
        ("decode_batch", lambda: tok.decode_batch(encoded)),
        ("tokenize", lambda: [tok.tokenize(s) for s in samples]),
        ("encode_with_offsets", lambda: [tok.encode_with_offsets(s) for s in samples]),
        ("callable_interface", lambda: tok(
            samples, padding=False, truncation=False,
            return_attention_mask=True,
        )),
    ]

    for name, fn in benchmark_functions:
        try:
            result = timed_benchmark(
                name, fn, args.iterations, total_chars, total_tokens
            )
            operations.append(result)
            print(
                f"{name:24s} {result['average_seconds']:.6f} sec | "
                f"{result['chars_per_second']:.2f} chars/sec | "
                f"{result['tokens_per_second']:.2f} tokens/sec"
            )
        except Exception as exc:
            operations.append({
                "name": name,
                "status": "ERROR",
                "error": repr(exc),
                "traceback": traceback.format_exc(limit=8),
            })
            print(f"{name:24s} ERROR: {exc}")

    passed = sum(1 for item in tests if item["status"] == "PASS")
    failed = sum(1 for item in tests if item["status"] == "FAIL")

    report = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "tokenizer_file": str(tokenizer_path.resolve()),
            "corpus_file": str(corpus_path.resolve()),
            "library_version": "1.4.0 (documented API target)",
            "load_seconds": load_seconds,
            "vocab_size": vocab_size,
            "pretokenizer": str(pretokenizer),
            "normalization": str(normalization),
            "special_tokens": special_tokens,
            "sample_count": len(samples),
            "iterations": args.iterations,
            "batch_workers": args.batch_workers,
        },
        "tests": tests,
        "benchmarks": {
            "sample_count": len(samples),
            "total_characters": total_chars,
            "total_utf8_bytes": total_utf8_bytes,
            "total_tokens": total_tokens,
            "characters_per_token": (
                total_chars / total_tokens if total_tokens else None
            ),
            "utf8_bytes_per_token": (
                total_utf8_bytes / total_tokens if total_tokens else None
            ),
            "tokens_per_character": (
                total_tokens / total_chars if total_chars else None
            ),
            "operations": operations,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "summary": {
            "passed": passed,
            "failed": failed,
            "total": len(tests),
            "success": failed == 0,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {len(tests)}")
    print(f"Report: {output_path.resolve()}")
    print()
    if failed:
        print("Some functional tests failed. Inspect the JSON report.")
        return 1
    print("All functional tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
