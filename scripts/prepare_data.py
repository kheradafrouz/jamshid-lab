"""Validate the packed u13 pre-training dataset and print split statistics.

Checks manifest + verification report (SHA-256 flags, token counts, format)
and optionally spot-decodes the first N tokens of each split to confirm the
reader works end-to-end. This script is read-only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()  # noqa: E402


from jamshid_lab.data import (  # noqa: E402
    U13Dataset,
    load_manifest,
    load_verification,
    validate_dataset_metadata,
)
from jamshid_lab.utils import get_logger  # noqa: E402

logger = get_logger("jamshid_lab.scripts.prepare_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=None,
                        help="Defaults to the configured pre-training directory")
    parser.add_argument("--spot-decode", type=int, default=513 * 4,
                        help="Decode the first K tokens of each split as a check")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    from jamshid_lab.config.base import DataConfig

    dataset_dir = args.dataset_dir or DataConfig().dataset_dir
    logger.info("Dataset directory: %s", dataset_dir)

    if args.skip_validation:
        manifest = load_manifest(dataset_dir)
        load_verification(dataset_dir)
        logger.warning("Manifest validation SKIPPED (--skip-validation).")
    else:
        manifest, _ = validate_dataset_metadata(dataset_dir)

    for split, info in manifest["splits"].items():
        document_count = info.get("documents")
        block_count = info.get("non_overlapping_blocks")
        document_text = f"{document_count:,}" if isinstance(document_count, int) else "?"
        block_text = f"{block_count:,}" if isinstance(block_count, int) else "?"
        logger.info(
            "%s: documents=%s tokens=%s context=%s blocks=%s",
            split,
            document_text,
            f"{info['total_tokens']:,}",
            info.get("context_length", "?"),
            block_text,
        )

        if args.spot_decode > 0:
            dataset = U13Dataset(
                path=Path(dataset_dir) / info["file"],
                token_count=int(info["total_tokens"]),
                context_length=int(info.get("context_length", 512)),
            )
            window = dataset[0]
            logger.info(
                "  spot decode: first window shape=%s min=%d max=%d "
                "(first 10 ids: %s)",
                window.shape, int(window.min()), int(window.max()),
                window[:10].tolist(),
            )
            del dataset

    logger.info("Dataset inspection complete.")


if __name__ == "__main__":
    main()
