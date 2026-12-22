"""Tokenizer adapters.

The lab's corpus is tokenized with the Hekmat tokenizer
(``hekmat_tokenizer`` package, pybind11). Tokenizer assets live in
``laboratory/tokenizer/v0.1/models/<name>/``; the *selected* model for
pre-training is ``Jamshid_v0.0.2_8k`` (see archive/readme and the dataset
manifest).

This adapter wraps loading, encoding and decoding so the training /
evaluation code never touches the raw API. The package is an *optional*
dependency: import errors are deferred until a tokenizer is actually
requested (pure loss/parameter work does not need it).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger("jamshid_lab.tokenization")

DEFAULT_TOKENIZER_DIR = os.environ.get(
    "JAMSHID_TOKENIZER_DIR", "tokenizer/models/Jamshid_v0.0.2_8k"
)


class TokenizerUnavailableError(RuntimeError):
    """Raised when the tokenizer package or assets are missing."""


class HekmatTokenizerAdapter:
    """Thin, uniform wrapper around HekmatTokenizer."""

    def __init__(self, model_dir: str | Path | None = None):
        model_dir = Path(model_dir or DEFAULT_TOKENIZER_DIR).expanduser()
        primary = model_dir / "hekmat.htok"
        if not model_dir.exists():
            raise TokenizerUnavailableError(
                f"Tokenizer directory not found: {model_dir}"
            )
        try:
            from hekmat_tokenizer import HekmatTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise TokenizerUnavailableError(
                "The 'hekmat_tokenizer' package is required for tokenization. "
                "Install it (pip install hekmat-tokenizer) or run tokenizer-free "
                "workflows (loss/parameter benchmarks)."
            ) from exc

        if primary.exists():
            self._tokenizer = HekmatTokenizer.from_file(str(primary))
        else:
            hf_json = model_dir / "tokenizer.json"
            if not hf_json.exists():
                raise TokenizerUnavailableError(
                    f"No tokenizer asset (hekmat.htok / tokenizer.json) in {model_dir}"
                )
            self._tokenizer = HekmatTokenizer.from_hf_json(str(hf_json))

        self.model_dir = model_dir
        self.vocab_size = int(self._tokenizer.vocab_size)
        self.eos_id = int(self._tokenizer.eos_token_id)
        logger.info(
            "Loaded tokenizer from %s (vocab=%d, eos=%d)",
            model_dir, self.vocab_size, self.eos_id,
        )

    # -- API ----------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text).ids)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        encodings = self._tokenizer.encode_batch(list(texts))
        return [list(enc.ids) for enc in encodings]

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode([int(i) for i in ids])

    def decode_batch(self, batches: list[list[int]]) -> list[str]:
        return [
            self._tokenizer.decode([int(i) for i in batch]) for batch in batches
        ]


def load_tokenizer(model_dir: str | Path | None = None) -> HekmatTokenizerAdapter:
    return HekmatTokenizerAdapter(model_dir or DEFAULT_TOKENIZER_DIR)
