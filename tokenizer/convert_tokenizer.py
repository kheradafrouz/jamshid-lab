import os
import pickle
import blobfile
from transformers import PreTrainedTokenizerFast
from transformers.integrations.tiktoken import convert_tiktoken_to_fast

# =========================================
# Configuration
# =========================================

INPUT_DIR = "./original_tokenizer_files"
OUTPUT_DIR = "./hf_tokenizer"

PKL_PATH = os.path.join(INPUT_DIR, "tokenizer.pkl")

# Fix blobfile Windows drive-path compatibility
blobfile.BlobFile = open

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(
    os.path.join(OUTPUT_DIR, "tiktoken"),
    exist_ok=True
)

# =========================================
# 1. Load original tokenizer
# =========================================

with open(PKL_PATH, "rb") as f:
    encoding = pickle.load(f)

assert encoding.__class__.__name__ == "Encoding"

ranks = encoding._mergeable_ranks
special_tokens = encoding._special_tokens

print("Original tokenizer:", encoding.name)
print("Mergeable vocabulary:", len(ranks))
print("Special tokens:", len(special_tokens))
print("Total vocabulary:", encoding.n_vocab)

# =========================================
# 2. Validate original token IDs
# =========================================

base_ids = sorted(ranks.values())

assert base_ids == list(range(len(ranks))), (
    "Mergeable token IDs are not contiguous!"
)

special_ids = sorted(special_tokens.values())

assert special_ids == list(
    range(len(ranks), encoding.n_vocab)
), "Special token IDs are not contiguous after base vocabulary!"

print("Original IDs validated.")

# =========================================
# 3. Convert to Hugging Face tokenizer.json
# =========================================

convert_tiktoken_to_fast(
    encoding,
    OUTPUT_DIR
)

print("Tokenizer JSON generated.")

# =========================================
# 4. Load as PreTrainedTokenizerFast
# =========================================

bos_token = "<|bos|>"
eos_token = "<|assistant_end|>"

additional_special_tokens = [
    token
    for token in special_tokens
    if token not in (bos_token, eos_token)
]

tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=os.path.join(
        OUTPUT_DIR,
        "tokenizer.json"
    ),
    bos_token=bos_token,
    eos_token=eos_token,
    additional_special_tokens=additional_special_tokens,
    clean_up_tokenization_spaces=False,
)

# =========================================
# 5. Verify vocabulary size
# =========================================

print("\n=== Vocabulary verification ===")

print("Original vocab:", encoding.n_vocab)
print("HF vocab_size:", tokenizer.vocab_size)
print("HF len:", len(tokenizer))

assert len(tokenizer) == encoding.n_vocab, (
    "Vocabulary size mismatch!"
)

# =========================================
# 6. Verify special token IDs
# =========================================

print("\n=== Special token verification ===")

for token, expected_id in special_tokens.items():

    actual_id = tokenizer.convert_tokens_to_ids(token)

    print(
        token,
        "Expected:", expected_id,
        "Actual:", actual_id
    )

    assert actual_id == expected_id, (
        f"ID mismatch for {token}"
    )

# =========================================
# 7. Verify encoding compatibility
# =========================================

print("\n=== Encoding verification ===")

test_texts = [
    "Hello world!",
    "This is a tokenizer test.",
    "سلام دنیا!",
    "آزمایش توکنایزر فارسی",
    "def hello(): print('Hello')",
    "1234567890",
    "The quick brown fox jumps over the lazy dog.",
]

for text in test_texts:

    original_ids = encoding.encode(
        text,
        allowed_special="all"
    )

    hf_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    assert original_ids == hf_ids, (
        f"Encoding mismatch:\n{text}"
    )

    original_decoded = encoding.decode(original_ids)
    hf_decoded = tokenizer.decode(
        hf_ids,
        skip_special_tokens=False
    )

    assert original_decoded == hf_decoded, (
        f"Decoding mismatch:\n{text}"
    )

    print("PASS:", repr(text))

# =========================================
# 8. Save final tokenizer
# =========================================

tokenizer.save_pretrained(OUTPUT_DIR)

print("\nConversion completed successfully!")
print("Saved to:", OUTPUT_DIR)
