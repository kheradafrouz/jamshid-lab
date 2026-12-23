#!/usr/bin/env python3
"""Full integrity scanner for Jamshid U13 token datasets.

Checks every split declared in manifest.json:
- manifest format and 13-bit storage contract
- exact file size implied by token count
- SHA-256 against manifest.json and verification_report.json
- every packed token ID against tokenizer.vocab_size
- unused padding bits in the final byte are zero
- EOS count (reported as diagnostic; not treated as an error because
  corpora may legitimately contain EOS inside encoded documents)

This scanner is read-only. It does not modify dataset files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

LOG = logging.getLogger("jamshid_u13_integrity")

FORMAT_ID = "jamshid-u13-bitpacked-v1"
BIT_WIDTH = 13
BIT_MASK = (1 << BIT_WIDTH) - 1
DEFAULT_CHUNK_TOKENS = 1_000_000


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def decode_token_range(
    raw: np.memmap,
    token_start: int,
    token_stop: int,
    total_tokens: int,
) -> np.ndarray:
    """Decode [token_start, token_stop) from an LSB-first 13-bit stream."""
    if token_start >= token_stop:
        return np.empty(0, dtype=np.uint16)

    indices = np.arange(token_start, token_stop, dtype=np.uint64)
    bit_positions = indices * BIT_WIDTH
    byte_positions = bit_positions >> 3
    shifts = (bit_positions & 7).astype(np.uint32)

    # For all but the final two tokens, three source bytes are available.
    # The final tokens are decoded separately below to avoid out-of-range
    # access when the stream ends in a partially used byte.
    safe_stop = max(token_start, min(token_stop, max(0, total_tokens - 2)))
    safe_count = safe_stop - token_start

    pieces: list[np.ndarray] = []
    if safe_count:
        bp = byte_positions[:safe_count].astype(np.int64)
        sh = shifts[:safe_count]
        b0 = raw[bp].astype(np.uint32)
        b1 = raw[bp + 1].astype(np.uint32)
        b2 = raw[bp + 2].astype(np.uint32)
        packed = b0 | (b1 << 8) | (b2 << 16)
        pieces.append(((packed >> sh) & BIT_MASK).astype(np.uint16))

    # At most two tokens need boundary-safe scalar decoding.
    for token_index in range(safe_stop, token_stop):
        bit_pos = token_index * BIT_WIDTH
        byte_pos, shift = divmod(bit_pos, 8)
        available = min(3, len(raw) - byte_pos)
        value = 0
        for offset in range(available):
            value |= int(raw[byte_pos + offset]) << (8 * offset)
        pieces.append(np.array([(value >> shift) & BIT_MASK], dtype=np.uint16))

    if not pieces:
        return np.empty(0, dtype=np.uint16)
    return np.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def check_split(
    dataset_dir: Path,
    split_name: str,
    split_meta: dict[str, Any],
    verification_split: dict[str, Any] | None,
    vocab_size: int,
    eos_id: int | None,
    chunk_tokens: int,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    filename = split_meta.get("file")
    token_count = split_meta.get("total_tokens")
    document_count = split_meta.get("documents")
    expected_hash = split_meta.get("sha256")

    if not isinstance(filename, str) or not filename:
        return {"verified": False, "errors": ["manifest split has no valid file name"]}

    path = dataset_dir / filename
    if not path.is_file():
        return {"file": filename, "verified": False, "errors": [f"file not found: {path}"]}

    try:
        token_count = int(token_count)
        if token_count < 0:
            raise ValueError
    except (TypeError, ValueError):
        return {"file": filename, "verified": False, "errors": ["invalid total_tokens in manifest"]}

    actual_size = path.stat().st_size
    expected_size = (token_count * BIT_WIDTH + 7) // 8
    if actual_size != expected_size:
        errors.append(
            f"file size mismatch: expected {expected_size:,} bytes from token count, "
            f"found {actual_size:,}"
        )

    actual_hash = sha256_file(path)
    if not isinstance(expected_hash, str) or actual_hash.lower() != expected_hash.lower():
        errors.append("SHA-256 does not match manifest.json")

    if verification_split is None:
        warnings.append("split is missing from verification_report.json")
    else:
        if verification_split.get("verified") is not True:
            errors.append("verification_report.json does not mark this split verified")
        if verification_split.get("sha256_matches") is not True:
            errors.append("verification_report.json does not mark SHA-256 as matching")
        report_tokens = verification_split.get("tokens")
        if report_tokens != token_count:
            errors.append(
                f"verification token count mismatch: report={report_tokens!r}, "
                f"manifest={token_count}"
            )
        report_hash = verification_split.get("sha256")
        if report_hash and str(report_hash).lower() != actual_hash.lower():
            errors.append("SHA-256 does not match verification_report.json")
        report_size = verification_split.get("file_size")
        if report_size is not None and report_size != actual_size:
            errors.append("file size does not match verification_report.json")

    min_id: int | None = None
    max_id: int | None = None
    eos_count = 0
    decoded = 0

    if actual_size > 0 and token_count > 0:
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        try:
            for start in range(0, token_count, chunk_tokens):
                stop = min(start + chunk_tokens, token_count)
                ids = decode_token_range(raw, start, stop, token_count)
                if ids.size != stop - start:
                    errors.append(
                        f"decoder produced {ids.size} IDs for expected range "
                        f"[{start}, {stop})"
                    )
                    break

                chunk_min = int(ids.min())
                chunk_max = int(ids.max())
                min_id = chunk_min if min_id is None else min(min_id, chunk_min)
                max_id = chunk_max if max_id is None else max(max_id, chunk_max)

                if chunk_max >= vocab_size:
                    bad_index = int(np.flatnonzero(ids >= vocab_size)[0])
                    errors.append(
                        f"token ID {int(ids[bad_index])} at absolute token index "
                        f"{start + bad_index} is >= vocab_size ({vocab_size})"
                    )
                    break

                if eos_id is not None:
                    eos_count += int(np.count_nonzero(ids == eos_id))
                decoded += int(ids.size)
        finally:
            del raw

    elif token_count != 0:
        errors.append("non-zero token count but file is empty")

    if decoded != token_count:
        errors.append(f"decoded token count mismatch: decoded={decoded}, expected={token_count}")

    # For 13-bit LSB-first packing, unused high bits of the final byte must be zero.
    used_bits_in_last_byte = (token_count * BIT_WIDTH) % 8
    padding_bits = 0
    if token_count and actual_size == expected_size and used_bits_in_last_byte:
        last_byte = path.open("rb")
        try:
            last_byte.seek(-1, 2)
            final_value = last_byte.read(1)[0]
        finally:
            last_byte.close()
        padding_mask = (0xFF << used_bits_in_last_byte) & 0xFF
        padding_bits = final_value & padding_mask
        if padding_bits:
            errors.append(
                f"non-zero padding bits in final byte: value=0x{padding_bits:02X}"
            )

    if eos_id is not None and isinstance(document_count, int):
        if eos_count != document_count:
            warnings.append(
                f"EOS count ({eos_count:,}) differs from document count "
                f"({document_count:,}); inspect if exactly one EOS per document is expected"
            )

    return {
        "file": filename,
        "documents": document_count,
        "tokens_expected": token_count,
        "tokens_decoded": decoded,
        "file_size": actual_size,
        "expected_file_size": expected_size,
        "sha256": actual_hash,
        "min_token_id": min_id,
        "max_token_id": max_id,
        "eos_id": eos_id,
        "eos_count": eos_count if eos_id is not None else None,
        "padding_bits_value": padding_bits,
        "verified": not errors,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=DEFAULT_CHUNK_TOKENS,
        help=f"tokens decoded per chunk (default: {DEFAULT_CHUNK_TOKENS:,})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="output JSON report (default: <dataset-dir>/integrity_report.json)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    dataset_dir = args.dataset_dir.resolve()
    if args.chunk_tokens <= 0:
        parser.error("--chunk-tokens must be positive")

    manifest_path = dataset_dir / "manifest.json"
    verification_path = dataset_dir / "verification_report.json"
    if not manifest_path.is_file():
        LOG.error("Missing %s", manifest_path)
        return 2
    if not verification_path.is_file():
        LOG.error("Missing %s", verification_path)
        return 2

    try:
        manifest = load_json(manifest_path)
        verification = load_json(verification_path)
    except Exception as exc:
        LOG.exception("Could not read dataset metadata: %s", exc)
        return 2

    global_errors: list[str] = []
    if manifest.get("format") != FORMAT_ID:
        global_errors.append(
            f"unexpected format: {manifest.get('format')!r}; expected {FORMAT_ID!r}"
        )

    storage = manifest.get("storage", {})
    if storage.get("bit_width") != BIT_WIDTH:
        global_errors.append(f"storage.bit_width must be {BIT_WIDTH}")
    if storage.get("byte_order") not in (None, "little"):
        global_errors.append("storage.byte_order must be 'little'")
    if storage.get("bit_order") not in (None, "least-significant-bit-first", "lsb-first", "lsb_first", "least_significant_bit_first"):
        global_errors.append("storage.bit_order is not recognized as LSB_first")

    tokenizer_meta = manifest.get("tokenizer", {})
    try:
        vocab_size = int(tokenizer_meta["vocab_size"])
        eos_id = int(tokenizer_meta["eos_id"])
    except (KeyError, TypeError, ValueError):
        LOG.error("manifest tokenizer metadata must contain integer vocab_size and eos_id")
        return 2

    if not (1 <= vocab_size <= (1 << BIT_WIDTH)):
        global_errors.append(f"invalid tokenizer vocab_size: {vocab_size}")
    if not (0 <= eos_id < vocab_size):
        global_errors.append(f"invalid eos_id: {eos_id} for vocab_size={vocab_size}")

    splits = manifest.get("splits")
    if not isinstance(splits, dict) or "train" not in splits or "validation" not in splits:
        LOG.error("manifest must contain train and validation splits")
        return 2

    verification_splits = verification.get("splits", {})
    results: dict[str, Any] = {}
    for split_name in ("train", "validation", "test"):
        if split_name not in splits:
            continue
        LOG.info("Scanning %s ...", split_name)
        result = check_split(
            dataset_dir=dataset_dir,
            split_name=split_name,
            split_meta=splits[split_name],
            verification_split=verification_splits.get(split_name),
            vocab_size=vocab_size,
            eos_id=eos_id,
            chunk_tokens=args.chunk_tokens,
        )
        results[split_name] = result
        if result.get("verified"):
            LOG.info(
                "%s: PASS | documents=%s | tokens=%s | sha256=%s",
                split_name,
                f"{result.get('documents'):,}" if isinstance(result.get("documents"), int) else "?",
                f"{result.get('tokens_decoded'):,}",
                result.get("sha256", "")[:16],
            )
        else:
            LOG.error("%s: FAIL | %s", split_name, "; ".join(result.get("errors", [])))
        for warning in result.get("warnings", []):
            LOG.warning("%s: %s", split_name, warning)

    all_splits_pass = all(r.get("verified") is True for r in results.values())
    overall_pass = not global_errors and all_splits_pass

    report = {
        "tool": "jamshid-u13-integrity-scanner",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "format": manifest.get("format"),
        "bit_width": BIT_WIDTH,
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "global_errors": global_errors,
        "splits": results,
        "verified": overall_pass,
    }

    report_path = args.report or (dataset_dir / "integrity_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if global_errors:
        for error in global_errors:
            LOG.error("DATASET: %s", error)

    LOG.info("Integrity report: %s", report_path)
    LOG.info("OVERALL RESULT: %s", "PASS" if overall_pass else "FAIL")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
