from pathlib import Path
from urllib.request import urlretrieve
import hashlib

BASE_DIR = Path(__file__).parent
TOKENIZER_DIR = BASE_DIR / "tokenizer_files"
TOKENIZER_FILE = TOKENIZER_DIR / "o200k_base.tiktoken"

URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"

EXPECTED_HASH = (
    "446a9538cb6c348e3516120d7c08b09f"
    "57c36495e2acfffe59a5bf8b0cfb1a2d"
)

TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)

if TOKENIZER_FILE.exists():
    print("Tokenizer already exists.")
    raise SystemExit(0)

print("Downloading GPT-4o tokenizer...")

TEMP_FILE = TOKENIZER_FILE.with_suffix(".tmp")

try:
    urlretrieve(URL, TEMP_FILE)

    actual_hash = hashlib.sha256(TEMP_FILE.read_bytes()).hexdigest()

    if actual_hash != EXPECTED_HASH:
        raise ValueError("SHA256 verification failed!")

    TEMP_FILE.replace(TOKENIZER_FILE)

    print(f"Tokenizer installed successfully: {TOKENIZER_FILE}")

finally:
    if TEMP_FILE.exists():
        TEMP_FILE.unlink()