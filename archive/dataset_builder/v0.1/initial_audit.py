from __future__ import annotations

import gc
import hashlib
import json
import logging
import random
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from datasketch import MinHash, MinHashLSH


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training")

FILES = [
    "train_00000.parquet",
    "train_00001.parquet",
    "train_00002.parquet",
    "test_00000.parquet",
]

BATCH_SIZE = 16_384

# Exact duplicate detection: ALL rows
# Near duplicate detection: representative sample only
NEAR_SAMPLE_SIZE = 50_000
LENGTH_SAMPLE_SIZE = 200_000

# MinHash + LSH
NUM_PERM = 128
LSH_THRESHOLD = 0.85
SHINGLE_SIZE = 3
MIN_WORDS_FOR_LSH = 5

RANDOM_SEED = 42

REPORT_FILE = DATA_DIR / "initial_audit_report.json"
LOG_FILE = DATA_DIR / "initial_audit.log"

# ============================================================
# REGEX
# ============================================================

WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

PERSIAN_SCRIPT_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"
)
LATIN_RE = re.compile(r"[a-zA-Z]")
DIGIT_RE = re.compile(r"\d")

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)
HTML_RE = re.compile(r"</?[A-Za-z][^>]*>")

CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
BIDI_RE = re.compile(r"[\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]")
ZERO_WIDTH_RE = re.compile(r"[\u200B\u200C\u200D\uFEFF]")
TATWEEL_RE = re.compile("\u0640")
DIACRITIC_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)
REPLACEMENT_RE = re.compile("\uFFFD")

PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
    force=True,
)

logger = logging.getLogger("JamshidAudit")


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_exact(text: str) -> str:
    """
    فقط فاصله‌های خالی را یکسان می‌کند.
    متن اصلی دیتاست تغییر نمی‌کند.
    """
    return WHITESPACE_RE.sub(" ", text).strip()


def normalize_similarity(text: str) -> str:
    """
    نرمال‌سازی مخصوص مقایسه شباهت:
    - Unicode NFKC
    - یکسان‌سازی ي/ی و ك/ک
    - حذف کشیده و اعراب
    - lowercase/casefold
    - یکسان‌سازی whitespace
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ي", "ی").replace("ى", "ی")
    text = text.replace("ك", "ک")
    text = TATWEEL_RE.sub("", text)
    text = DIACRITIC_RE.sub("", text)

    return WHITESPACE_RE.sub(" ", text).strip().casefold()


def safe_preview(text: str, limit: int = 300) -> str:
    """نمونه متنی برای گزارش؛ اطلاعات تماس متداول را مخفی می‌کند."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = URL_RE.sub("[URL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text[:limit]


# ============================================================
# STATISTICS
# ============================================================

def new_stats():
    return {
        "rows": 0,
        "null": 0,
        "empty": 0,
        "valid": 0,

        "exact_duplicates": 0,
        "unique": 0,

        "characters": 0,
        "utf8_bytes": 0,
        "words": 0,
        "whitespace": 0,

        "persian_script_chars": 0,
        "latin_chars": 0,
        "digits": 0,

        "urls": 0,
        "emails": 0,
        "html_tags": 0,

        "control_chars": 0,
        "bidi_controls": 0,
        "zero_width_chars": 0,
        "tatweel_chars": 0,
        "diacritics": 0,
        "replacement_chars": 0,

        "under_20_chars": 0,
        "under_50_chars": 0,
        "over_2000_chars": 0,
        "over_10000_chars": 0,

        "length_sum": 0,
        "max_length": 0,
    }


def count_regex(pattern, text):
    return sum(1 for _ in pattern.finditer(text))


def update_stats(stats, text):
    length = len(text)

    stats["valid"] += 1
    stats["characters"] += length
    stats["utf8_bytes"] += len(text.encode("utf-8"))
    stats["words"] += len(WORD_RE.findall(text))
    stats["whitespace"] += sum(1 for c in text if c.isspace())

    stats["length_sum"] += length
    stats["max_length"] = max(stats["max_length"], length)

    stats["persian_script_chars"] += count_regex(
        PERSIAN_SCRIPT_RE, text
    )
    stats["latin_chars"] += count_regex(LATIN_RE, text)
    stats["digits"] += count_regex(DIGIT_RE, text)

    stats["urls"] += count_regex(URL_RE, text)
    stats["emails"] += count_regex(EMAIL_RE, text)
    stats["html_tags"] += count_regex(HTML_RE, text)

    stats["control_chars"] += count_regex(CONTROL_RE, text)
    stats["bidi_controls"] += count_regex(BIDI_RE, text)
    stats["zero_width_chars"] += count_regex(ZERO_WIDTH_RE, text)
    stats["tatweel_chars"] += count_regex(TATWEEL_RE, text)
    stats["diacritics"] += count_regex(DIACRITIC_RE, text)
    stats["replacement_chars"] += count_regex(REPLACEMENT_RE, text)

    if length < 20:
        stats["under_20_chars"] += 1

    if length < 50:
        stats["under_50_chars"] += 1

    if length > 2_000:
        stats["over_2000_chars"] += 1

    if length > 10_000:
        stats["over_10000_chars"] += 1


def reservoir_add(reservoir, item, seen, maximum, rng):
    if len(reservoir) < maximum:
        reservoir.append(item)
        return

    index = rng.randrange(seen)

    if index < maximum:
        reservoir[index] = item


# ============================================================
# MINHASH
# ============================================================

def make_shingles(text):
    text = normalize_similarity(text)
    words = WORD_RE.findall(text)

    if len(words) < MIN_WORDS_FOR_LSH:
        return None

    shingles = {
        " ".join(words[i:i + SHINGLE_SIZE]).encode("utf-8")
        for i in range(len(words) - SHINGLE_SIZE + 1)
    }

    return shingles if shingles else None


def make_minhash(shingles):
    mh = MinHash(
        num_perm=NUM_PERM,
        seed=RANDOM_SEED,
    )

    for shingle in shingles:
        mh.update(shingle)

    return mh


def estimate_similarity(signature_a, signature_b):
    a = np.frombuffer(signature_a, dtype="<u8")
    b = np.frombuffer(signature_b, dtype="<u8")

    return float(np.mean(a == b))


def run_near_duplicate_audit(sample_documents):
    """
    MinHash + LSH روی نمونه تصادفی از اسناد یکتا.
    این بخش آمار کل دیتاست تولید نمی‌کند.
    """

    logger.info("=" * 70)
    logger.info("STARTING MINHASH + LSH")
    logger.info("Sample documents: %s", f"{len(sample_documents):,}")
    logger.info("Threshold: %.2f", LSH_THRESHOLD)
    logger.info("=" * 70)

    lsh = MinHashLSH(
        threshold=LSH_THRESHOLD,
        num_perm=NUM_PERM,
    )

    signatures = {}

    near_count = 0
    skipped_short = 0
    examples = []

    for index, item in enumerate(sample_documents):
        text = item["text"]

        shingles = make_shingles(text)

        if shingles is None:
            skipped_short += 1
            continue

        mh = make_minhash(shingles)
        signature = np.asarray(mh.hashvalues, dtype="<u8").tobytes()

        candidates = lsh.query(mh)

        best_match = None
        best_similarity = 0.0

        for candidate_id in candidates:
            similarity = estimate_similarity(
                signature,
                signatures[candidate_id]["signature"],
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = candidate_id

        if (
            best_match is not None
            and best_similarity >= LSH_THRESHOLD
        ):
            near_count += 1

            if len(examples) < 100:
                matched = signatures[best_match]

                examples.append({
                    "similarity_estimate": round(best_similarity, 5),
                    "source": item["source"],
                    "row_number": item["row_number"],
                    "matched_source": matched["source"],
                    "matched_row_number": matched["row_number"],
                    "text_a": safe_preview(text),
                    "text_b": safe_preview(matched["text"]),
                })

        # Insert all sampled documents so later documents can match them.
        key = str(index)

        lsh.insert(key, mh)

        signatures[key] = {
            "signature": signature,
            "source": item["source"],
            "row_number": item["row_number"],
            "text": text,
        }

        if (index + 1) % 5_000 == 0:
            logger.info(
                "LSH progress: %s/%s | near matches: %s",
                f"{index + 1:,}",
                f"{len(sample_documents):,}",
                f"{near_count:,}",
            )

    return {
        "method": "MinHash + LSH",
        "scope": "random sample of exact-unique documents",
        "sample_size": len(sample_documents),
        "num_perm": NUM_PERM,
        "threshold": LSH_THRESHOLD,
        "shingle_size_words": SHINGLE_SIZE,
        "minimum_words": MIN_WORDS_FOR_LSH,
        "near_duplicate_documents_in_sample": near_count,
        "short_documents_skipped": skipped_short,
        "near_duplicate_rate_percent": round(
            near_count / max(len(sample_documents) - skipped_short, 1) * 100,
            4,
        ),
        "examples": examples,
        "warning": (
            "This is a sample estimate, not a full-corpus near-duplicate count. "
            "LSH can miss similar pairs and MinHash similarity is approximate."
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()
    rng = random.Random(RANDOM_SEED)

    total = new_stats()
    per_file = {}

    # All Train hashes remain available while processing Test.
    train_hashes = set()

    # Used to identify repeated rows inside Test.
    test_hashes = set()

    length_sample = []
    near_sample = []

    valid_rows_seen = 0
    unique_rows_seen = 0

    split_report = {
        "train_exact_duplicates": 0,
        "test_exact_duplicates_total": 0,
        "test_exact_matches_to_train": 0,
        "test_exact_duplicates_within_test": 0,
    }

    general_samples = []
    exact_duplicate_examples = []

    logger.info("=" * 70)
    logger.info("JAMSHID INITIAL DATASET AUDIT")
    logger.info("Files: %s", FILES)
    logger.info("Batch size: %s", f"{BATCH_SIZE:,}")
    logger.info("=" * 70)

    for file_index, filename in enumerate(FILES, 1):
        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset file not found: {path}"
            )

        parquet = pq.ParquetFile(path)

        file_stats = new_stats()
        per_file[filename] = file_stats

        file_rows = 0
        file_start = time.time()

        is_test = filename.startswith("test_")

        logger.info("-" * 70)
        logger.info("FILE %d/%d: %s", file_index, len(FILES), filename)
        logger.info("Rows: %s", f"{parquet.metadata.num_rows:,}")

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["text"],
            use_threads=True,
        ):
            texts = batch.column(0).to_pylist()

            for row_number, raw_text in enumerate(texts, start=file_rows + 1):
                file_rows += 1

                total["rows"] += 1
                file_stats["rows"] += 1

                if raw_text is None:
                    total["null"] += 1
                    file_stats["null"] += 1
                    continue

                # Preserve raw text for statistics and samples.
                # Normalize only for empty checks and exact hash.
                normalized = normalize_exact(raw_text)

                if not normalized:
                    total["empty"] += 1
                    file_stats["empty"] += 1
                    continue

                update_stats(total, raw_text)
                update_stats(file_stats, raw_text)

                valid_rows_seen += 1

                reservoir_add(
                    length_sample,
                    len(raw_text),
                    valid_rows_seen,
                    LENGTH_SAMPLE_SIZE,
                    rng,
                )

                if len(general_samples) < 20:
                    general_samples.append({
                        "source": filename,
                        "row_number": row_number,
                        "text": safe_preview(raw_text, 500),
                    })

                digest = hashlib.sha256(
                    normalized.encode("utf-8")
                ).digest()

                if not is_test:
                    if digest in train_hashes:
                        total["exact_duplicates"] += 1
                        file_stats["exact_duplicates"] += 1
                        split_report["train_exact_duplicates"] += 1

                        if len(exact_duplicate_examples) < 50:
                            exact_duplicate_examples.append({
                                "type": "duplicate_inside_train",
                                "source": filename,
                                "row_number": row_number,
                                "text": safe_preview(raw_text),
                            })

                        continue

                    train_hashes.add(digest)

                else:
                    if digest in train_hashes:
                        total["exact_duplicates"] += 1
                        file_stats["exact_duplicates"] += 1

                        split_report["test_exact_duplicates_total"] += 1
                        split_report["test_exact_matches_to_train"] += 1

                        if len(exact_duplicate_examples) < 50:
                            exact_duplicate_examples.append({
                                "type": "test_matches_train",
                                "source": filename,
                                "row_number": row_number,
                                "text": safe_preview(raw_text),
                            })

                        continue

                    if digest in test_hashes:
                        total["exact_duplicates"] += 1
                        file_stats["exact_duplicates"] += 1

                        split_report["test_exact_duplicates_total"] += 1
                        split_report["test_exact_duplicates_within_test"] += 1

                        continue

                    test_hashes.add(digest)

                # This row is the first occurrence of its normalized text.
                total["unique"] += 1
                file_stats["unique"] += 1
                unique_rows_seen += 1

                reservoir_add(
                    near_sample,
                    {
                        "source": filename,
                        "row_number": row_number,
                        "text": raw_text,
                    },
                    unique_rows_seen,
                    NEAR_SAMPLE_SIZE,
                    rng,
                )

            elapsed = max(time.time() - start_time, 0.001)
            speed = total["rows"] / elapsed

            progress = (
                file_rows / parquet.metadata.num_rows * 100
                if parquet.metadata.num_rows else 100
            )

            logger.info(
                "[%s] %.2f%% | rows=%s | unique=%s | exact_dup=%s | "
                "speed=%.0f rows/sec",
                filename,
                progress,
                f"{total['rows']:,}",
                f"{total['unique']:,}",
                f"{total['exact_duplicates']:,}",
                speed,
            )

            del texts
            del batch

        logger.info(
            "FILE COMPLETED: %s | rows=%s | time=%.2fs",
            filename,
            f"{file_rows:,}",
            time.time() - file_start,
        )

        gc.collect()

    # ========================================================
    # LENGTH DISTRIBUTION
    # ========================================================

    sorted_lengths = sorted(length_sample)

    median_length = (
        statistics.median(sorted_lengths)
        if sorted_lengths else 0
    )

    p95_length = (
        sorted_lengths[int((len(sorted_lengths) - 1) * 0.95)]
        if sorted_lengths else 0
    )

    # ========================================================
    # MINHASH + LSH SAMPLE AUDIT
    # ========================================================

    near_report = run_near_duplicate_audit(near_sample)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    elapsed = time.time() - start_time

    report = {
        "metadata": {
            "files": FILES,
            "elapsed_seconds": round(elapsed, 2),
            "rows_per_second": round(
                total["rows"] / max(elapsed, 0.001)
            ),
            "batch_size": BATCH_SIZE,
        },

        "exact_deduplication": {
            "method": "SHA-256",
            "normalization": "Unicode unchanged; whitespace collapsed",
            "total_exact_duplicates": total["exact_duplicates"],
            "unique_rows": total["unique"],
            "train_exact_duplicates": split_report[
                "train_exact_duplicates"
            ],
            "test_exact_duplicates": split_report[
                "test_exact_duplicates_total"
            ],
            "test_matches_to_train": split_report[
                "test_exact_matches_to_train"
            ],
            "test_duplicates_within_test": split_report[
                "test_exact_duplicates_within_test"
            ],
        },

        "near_deduplication": near_report,

        "dataset": {
            "rows": total["rows"],
            "null": total["null"],
            "empty_after_whitespace_normalization": total["empty"],
            "valid_rows": total["valid"],
            "unique_rows_after_exact_dedup": total["unique"],
            "total_characters": total["characters"],
            "total_utf8_bytes": total["utf8_bytes"],
            "total_words": total["words"],
            "mean_length_exact": round(
                total["length_sum"] / max(total["valid"], 1), 3
            ),
            "median_length_approx": median_length,
            "p95_length_approx": p95_length,
            "max_length": total["max_length"],
        },

        "language_and_unicode": {
            "arabic_script_chars": total["persian_script_chars"],
            "latin_chars": total["latin_chars"],
            "digits": total["digits"],
            "control_chars": total["control_chars"],
            "bidi_controls": total["bidi_controls"],
            "zero_width_chars": total["zero_width_chars"],
            "tatweel_chars": total["tatweel_chars"],
            "diacritics": total["diacritics"],
            "replacement_chars": total["replacement_chars"],
            "note": (
                "Arabic-script count includes Persian and other Arabic-block "
                "characters; it is not an exact Persian-language count."
            ),
        },

        "content_indicators": {
            "urls": total["urls"],
            "emails": total["emails"],
            "html_tags": total["html_tags"],
        },

        "quality": {
            "under_20_chars": total["under_20_chars"],
            "under_50_chars": total["under_50_chars"],
            "over_2000_chars": total["over_2000_chars"],
            "over_10000_chars": total["over_10000_chars"],
        },

        "per_file": per_file,

        "sampling": {
            "length_sample_size": len(length_sample),
            "near_duplicate_sample_size": len(near_sample),
            "random_seed": RANDOM_SEED,
            "median_and_p95_are_approximate": True,
        },

        "samples": {
            "general": general_samples,
            "exact_duplicates": exact_duplicate_examples,
        },
    }

    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info("=" * 70)
    logger.info("AUDIT COMPLETED")
    logger.info("Rows: %s", f"{total['rows']:,}")
    logger.info("Unique: %s", f"{total['unique']:,}")
    logger.info("Exact duplicates: %s", f"{total['exact_duplicates']:,}")
    logger.info(
        "Test -> Train exact overlap: %s",
        f"{split_report['test_exact_matches_to_train']:,}",
    )
    logger.info("Near sample size: %s", f"{len(near_sample):,}")
    logger.info("Report: %s", REPORT_FILE)
    logger.info("Total time: %.2f seconds", elapsed)
    logger.info("=" * 70)

    print("\nFINAL REPORT")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()