"""Optional adapter for the external Hekmat Tokenizer package."""

from pathlib import Path
import os


def load_hekmat_tokenizer(path=None):
    try:
        from hekmat_tokenizer import HekmatTokenizer
    except ImportError as exc:
        raise ImportError(
            "Install the Hekmat Tokenizer Python package before using this adapter."
        ) from exc

    raw_path = path or os.environ.get("JAMSHID_TOKENIZER_PATH")
    if not raw_path:
        raise ValueError(
            "Pass tokenizer path or set JAMSHID_TOKENIZER_PATH."
        )
    tokenizer_path = Path(raw_path)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
    return HekmatTokenizer.from_file(str(tokenizer_path))


def encode_texts(tokenizer, texts, workers=0):
    """Encode text batch using the documented Hekmat API."""
    return tokenizer.encode_batch(texts, workers=workers, allow_special=True)
