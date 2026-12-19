from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata

from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent

PARQUET_PATH = Path(
    r"E:\Project\Jamshid\dataset\pre-training\train_00002.parquet"
)
REPORT_PATH = ROOT / "zoomit_source_audit.json"

BATCH_SIZE = 8192
MAX_EXAMPLES = 50

EXPECTED_ROWS = 156_792
EXPECTED_TEXT_CHARS = 538_840_488

EXPECTED_FIELDS = [
    "text",
    "title",
    "topic",
    "article_url",
    "website_url",
    "author",
]


# ============================================================
# Patterns
# ============================================================

URL_RE = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)

HTML_TAG_RE = re.compile(
    r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*?)?\s*/?>"
)

HTML_ENTITY_RE = re.compile(
    r"&(?:#[0-9]{1,7}|#x[0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});"
)


# ============================================================
# Helpers
# ============================================================

def normalize_whitespace(text: str) -> str:
    """
    Same normalization policy as the previous exact audit:
    collapse whitespace and trim outer whitespace.
    Does not alter Unicode characters.
    """
    return " ".join(text.split())


def percentile(sorted_values: list[int], p: float) -> float | None:
    if not sorted_values:
        return None

    index = math.ceil(p * len(sorted_values)) - 1
    index = max(0, min(index, len(sorted_values) - 1))

    return float(sorted_values[index])


def median(sorted_values: list[int]) -> float | None:
    n = len(sorted_values)

    if n == 0:
        return None

    middle = n // 2

    if n % 2:
        return float(sorted_values[middle])

    return (
        sorted_values[middle - 1] +
        sorted_values[middle]
    ) / 2


def get_host(url: str) -> str | None:
    try:
        host = urlsplit(url).hostname
        return host.lower() if host else None
    except ValueError:
        return None


def is_zoomit_domain(host: str | None) -> bool:
    if not host:
        return False

    return host == "zoomit.ir" or host.endswith(".zoomit.ir")


def add_example(target: list, item: dict) -> None:
    if len(target) < MAX_EXAMPLES:
        target.append(item)


# ============================================================
# Main audit
# ============================================================

def main() -> None:

    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Parquet file not found: {PARQUET_PATH}"
        )

    parquet = pq.ParquetFile(PARQUET_PATH)

    available_fields = parquet.schema_arrow.names

    missing_fields = [
        field
        for field in EXPECTED_FIELDS
        if field not in available_fields
    ]

    if "text" not in available_fields:
        raise RuntimeError(
            "Required field 'text' does not exist.\n"
            f"Available fields: {available_fields}"
        )

    fields_to_read = [
        field
        for field in EXPECTED_FIELDS
        if field in available_fields
    ]

    print("=" * 70)
    print("ZOOMIT DATASET SOURCE AUDIT")
    print("=" * 70)
    print(f"File: {PARQUET_PATH}")
    print(f"Parquet rows: {parquet.metadata.num_rows:,}")
    print(f"Available fields: {available_fields}")
    print(f"Missing expected fields: {missing_fields}")
    print("=" * 70)

    # --------------------------------------------------------
    # Field statistics
    # --------------------------------------------------------

    field_stats = {
        field: {
            "null": 0,
            "empty": 0,
            "whitespace_only": 0,
        }
        for field in EXPECTED_FIELDS
    }

    distinct_values = {
        field: set()
        for field in EXPECTED_FIELDS
        if field != "text"
    }

    topic_counts = Counter()
    author_counts = Counter()
    article_hosts = Counter()
    website_hosts = Counter()

    # --------------------------------------------------------
    # Duplicate tracking
    # --------------------------------------------------------

    seen_text_hashes = set()

    seen_article_urls = {}
    seen_titles = {}

    duplicate_text_rows = 0
    duplicate_article_url_rows = 0
    duplicate_title_rows = 0

    duplicate_url_examples = []
    duplicate_title_examples = []

    # --------------------------------------------------------
    # Text statistics
    # --------------------------------------------------------

    text_rows = 0
    total_characters = 0
    total_utf8_bytes = 0
    total_words = 0

    text_lengths = []

    content_counts = Counter()
    content_rows = Counter()

    unicode_counts = Counter()

    flagged_examples = []

    # --------------------------------------------------------
    # Scan
    # --------------------------------------------------------

    global_row_number = 0

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=fields_to_read,
        ),
        start=1,
    ):

        records = batch.to_pylist()

        for record in records:

            global_row_number += 1

            row_values = {}

            # ------------------------------------------------
            # Validate fields
            # ------------------------------------------------

            for field in fields_to_read:

                value = record.get(field)

                if value is None:
                    field_stats[field]["null"] += 1
                    row_values[field] = None
                    continue

                if not isinstance(value, str):
                    value = str(value)

                row_values[field] = value

                if value == "":
                    field_stats[field]["empty"] += 1

                elif not value.strip():
                    field_stats[field]["whitespace_only"] += 1

                if field != "text" and value.strip():
                    distinct_values[field].add(value)

            # ------------------------------------------------
            # Metadata: topic
            # ------------------------------------------------

            topic = row_values.get("topic")

            if topic and topic.strip():
                topic_counts[topic] += 1

            # ------------------------------------------------
            # Metadata: author
            # ------------------------------------------------

            author = row_values.get("author")

            if author and author.strip():
                author_counts[author] += 1

            # ------------------------------------------------
            # Metadata: article URL
            # ------------------------------------------------

            article_url = row_values.get("article_url")

            if article_url and article_url.strip():

                article_url = article_url.strip()

                host = get_host(article_url)

                if host:
                    article_hosts[host] += 1

                    if not is_zoomit_domain(host):
                        content_rows["article_url_non_zoomit_domain"] += 1

                if article_url in seen_article_urls:

                    duplicate_article_url_rows += 1

                    add_example(
                        duplicate_url_examples,
                        {
                            "row": global_row_number,
                            "first_row": seen_article_urls[article_url],
                            "article_url": article_url,
                            "title": row_values.get("title"),
                        },
                    )

                else:
                    seen_article_urls[article_url] = global_row_number

            # ------------------------------------------------
            # Metadata: website URL
            # ------------------------------------------------

            website_url = row_values.get("website_url")

            if website_url and website_url.strip():

                host = get_host(website_url.strip())

                if host:
                    website_hosts[host] += 1

            # ------------------------------------------------
            # Metadata: title
            # ------------------------------------------------

            title = row_values.get("title")

            if title and title.strip():

                normalized_title = " ".join(title.split())

                if normalized_title in seen_titles:

                    duplicate_title_rows += 1

                    add_example(
                        duplicate_title_examples,
                        {
                            "row": global_row_number,
                            "first_row": seen_titles[normalized_title],
                            "title": title,
                            "article_url": article_url,
                        },
                    )

                else:
                    seen_titles[normalized_title] = global_row_number

            # ------------------------------------------------
            # Main text
            # ------------------------------------------------

            text = row_values.get("text")

            if text is None:
                continue

            text_rows += 1

            text_length = len(text)
            word_count = len(text.split())

            text_lengths.append(text_length)

            total_characters += text_length
            total_utf8_bytes += len(text.encode("utf-8"))
            total_words += word_count

            # ------------------------------------------------
            # Exact duplicate check
            # ------------------------------------------------

            normalized_text = normalize_whitespace(text)

            digest = hashlib.sha256(
                normalized_text.encode("utf-8")
            ).digest()

            if digest in seen_text_hashes:
                duplicate_text_rows += 1
            else:
                seen_text_hashes.add(digest)

            # ------------------------------------------------
            # Content indicators
            # ------------------------------------------------

            urls = URL_RE.findall(text)
            emails = EMAIL_RE.findall(text)
            html_tags = HTML_TAG_RE.findall(text)
            html_entities = HTML_ENTITY_RE.findall(text)

            content_counts["url_occurrences"] += len(urls)
            content_counts["email_occurrences"] += len(emails)
            content_counts["html_tag_occurrences"] += len(html_tags)
            content_counts["html_entity_occurrences"] += len(html_entities)

            if urls:
                content_rows["documents_with_urls"] += 1

            if emails:
                content_rows["documents_with_emails"] += 1

            if html_tags:
                content_rows["documents_with_html_tags"] += 1

            if html_entities:
                content_rows["documents_with_html_entities"] += 1

            # ------------------------------------------------
            # Unicode inspection
            # ------------------------------------------------

            unicode_counts["U+200B_ZERO_WIDTH_SPACE"] += text.count("\u200b")
            unicode_counts["U+200C_ZERO_WIDTH_NON_JOINER"] += text.count("\u200c")
            unicode_counts["U+200D_ZERO_WIDTH_JOINER"] += text.count("\u200d")
            unicode_counts["U+2060_WORD_JOINER"] += text.count("\u2060")
            unicode_counts["U+FEFF_BOM"] += text.count("\ufeff")
            unicode_counts["U+0640_TATWEEL"] += text.count("\u0640")
            unicode_counts["U+FFFD_REPLACEMENT"] += text.count("\ufffd")

            unicode_counts["bidi_controls"] += sum(
                text.count(chr(code))
                for code in (
                    0x061C,
                    0x200E,
                    0x200F,
                    0x202A,
                    0x202B,
                    0x202C,
                    0x202D,
                    0x202E,
                    0x2066,
                    0x2067,
                    0x2068,
                    0x2069,
                )
            )

            unicode_counts["arabic_presentation_forms"] += sum(
                1
                for char in text
                if (
                    0xFB50 <= ord(char) <= 0xFDFF
                    or 0xFE70 <= ord(char) <= 0xFEFF
                )
            )

            unicode_counts["diacritics"] += sum(
                1
                for char in text
                if unicodedata.category(char) in ("Mn", "Mc", "Me")
            )

            unicode_counts["leading_or_trailing_whitespace_rows"] += (
                1 if text != text.strip() else 0
            )

            # Ignore ordinary line breaks and tabs when counting
            # unusual Unicode control characters.
            unicode_counts["other_control_chars"] += sum(
                1
                for char in text
                if (
                    unicodedata.category(char) == "Cc"
                    and char not in "\n\r\t"
                )
            )

            # ------------------------------------------------
            # Flag suspicious rows
            # ------------------------------------------------

            flags = []

            if emails:
                flags.append("contains_email")

            if html_tags:
                flags.append("contains_html_tag")

            if html_entities:
                flags.append("contains_html_entity")

            if "\u200b" in text:
                flags.append("contains_zwsp")

            if "\ufffd" in text:
                flags.append("contains_replacement_character")

            if unicode_counts["arabic_presentation_forms"] > 0:
                # The global counter is cumulative, so inspect
                # the current row directly below.
                pass

            current_presentation_forms = any(
                0xFB50 <= ord(char) <= 0xFDFF
                or 0xFE70 <= ord(char) <= 0xFEFF
                for char in text
            )

            if current_presentation_forms:
                flags.append("contains_arabic_presentation_forms")

            if flags:
                add_example(
                    flagged_examples,
                    {
                        "row": global_row_number,
                        "title": title,
                        "topic": topic,
                        "author": author,
                        "article_url": article_url,
                        "flags": flags,
                    },
                )

        if batch_number % 5 == 0:
            print(
                f"Progress: {global_row_number:,}/"
                f"{parquet.metadata.num_rows:,} rows"
            )

    # ========================================================
    # Finalize
    # ========================================================

    sorted_lengths = sorted(text_lengths)

    report = {
        "metadata": {
            "file": PARQUET_PATH.name,
            "rows_in_parquet_metadata": parquet.metadata.num_rows,
            "rows_scanned": global_row_number,
            "batch_size": BATCH_SIZE,
        },

        "schema": {
            "available_fields": available_fields,
            "expected_fields": EXPECTED_FIELDS,
            "missing_expected_fields": missing_fields,
            "has_all_six_expected_fields": not missing_fields,
        },

        "field_integrity": {
            "fields": field_stats,
            "distinct_values": {
                field: len(values)
                for field, values in distinct_values.items()
            },
        },

        "dataset_checks": {
            "expected_rows": EXPECTED_ROWS,
            "actual_rows": text_rows,
            "row_count_matches_dataset_card": (
                text_rows == EXPECTED_ROWS
            ),

            "expected_text_characters": EXPECTED_TEXT_CHARS,
            "actual_text_characters": total_characters,
            "text_character_count_matches_dataset_card": (
                total_characters == EXPECTED_TEXT_CHARS
            ),

            "exact_duplicate_text_rows": duplicate_text_rows,
            "unique_texts_after_whitespace_normalization": (
                len(seen_text_hashes)
            ),
        },

        "text_statistics": {
            "rows": text_rows,
            "total_characters": total_characters,
            "total_utf8_bytes": total_utf8_bytes,
            "total_words": total_words,
            "mean_characters": (
                total_characters / text_rows if text_rows else 0
            ),
            "mean_words": (
                total_words / text_rows if text_rows else 0
            ),
            "median_characters": median(sorted_lengths),
            "p95_characters": percentile(sorted_lengths, 0.95),
            "max_characters": (
                max(sorted_lengths) if sorted_lengths else 0
            ),
            "over_2000_characters": sum(
                length > 2000 for length in text_lengths
            ),
            "over_10000_characters": sum(
                length > 10000 for length in text_lengths
            ),
        },

        "metadata_integrity": {
            "distinct_topics": len(topic_counts),
            "distinct_authors": len(author_counts),
            "distinct_article_urls": len(seen_article_urls),
            "distinct_titles": len(seen_titles),
            "duplicate_article_url_rows": duplicate_article_url_rows,
            "duplicate_title_rows": duplicate_title_rows,

            "top_topics": [
                {"topic": name, "rows": count}
                for name, count in topic_counts.most_common(30)
            ],

            "top_authors": [
                {"author": name, "rows": count}
                for name, count in author_counts.most_common(30)
            ],

            "article_url_hosts": dict(article_hosts.most_common()),
            "website_url_hosts": dict(website_hosts.most_common()),
        },

        "content_indicators": {
            "occurrences": dict(content_counts),
            "documents": dict(content_rows),
        },

        "unicode": dict(unicode_counts),

        "examples": {
            "duplicate_article_urls": duplicate_url_examples,
            "duplicate_titles": duplicate_title_examples,
            "flagged_documents": flagged_examples,
        },
    }

    # --------------------------------------------------------
    # Write report
    # --------------------------------------------------------

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("ZOOMIT AUDIT COMPLETED")
    print("=" * 70)

    print(f"Rows scanned: {text_rows:,}")
    print(f"Text characters: {total_characters:,}")
    print(f"Text words: {total_words:,}")
    print(f"Unique texts: {len(seen_text_hashes):,}")
    print(f"Duplicate text rows: {duplicate_text_rows:,}")

    print()
    print(f"Missing schema fields: {missing_fields}")
    print(f"Distinct topics: {len(topic_counts):,}")
    print(f"Distinct authors: {len(author_counts):,}")
    print(f"Distinct article URLs: {len(seen_article_urls):,}")
    print(f"Duplicate article URLs: {duplicate_article_url_rows:,}")
    print(f"Duplicate titles: {duplicate_title_rows:,}")

    print()
    print(f"URL occurrences: {content_counts['url_occurrences']:,}")
    print(f"Email occurrences: {content_counts['email_occurrences']:,}")
    print(f"HTML tags: {content_counts['html_tag_occurrences']:,}")
    print(f"HTML entities: {content_counts['html_entity_occurrences']:,}")

    print()
    print(f"U+200B ZWSP: {unicode_counts['U+200B_ZERO_WIDTH_SPACE']:,}")
    print(f"U+200C ZWNJ: {unicode_counts['U+200C_ZERO_WIDTH_NON_JOINER']:,}")
    print(
        "Arabic presentation forms: "
        f"{unicode_counts['arabic_presentation_forms']:,}"
    )

    print()
    print(f"Report: {REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()