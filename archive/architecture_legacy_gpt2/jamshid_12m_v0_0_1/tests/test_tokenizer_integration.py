from pathlib import Path

from jamshid import GPT2Config
from jamshid.tokenizer import load_hekmat_tokenizer, encode_texts


TOKENIZER_PATH = Path(
    r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\models"
    r"\Jamshid_v0.0.1_8k\hekmat.htok"
)


def main():
    print("Loading Hekmat Tokenizer...")

    tok = load_hekmat_tokenizer(TOKENIZER_PATH)

    vocab_size = tok.get_vocab_size()

    print("Vocabulary size:", vocab_size)
    print("Expected vocabulary:", GPT2Config().vocab_size)
    print("Special tokens:", tok.special_tokens)
    print("Pretokenizer:", tok.pretokenizer)
    print("Normalization:", tok.normalization)

    assert vocab_size == GPT2Config().vocab_size, (
        f"Vocabulary mismatch: {vocab_size}"
    )

    samples = [
        "سلام دنیا!",
        "Hello world!",
        "مدل زبانی Jamshid در حال آموزش است.",
        "The transformer architecture predicts the next token.",
        "زبان فارسی و English در یک مدل.",
    ]

    print("\nEncoding samples...")

    for text, ids in zip(samples, encode_texts(tok, samples)):
        assert len(ids) > 0
        assert all(0 <= token_id < vocab_size for token_id in ids)

        decoded = tok.decode(ids)

        print("\nOriginal:", text)
        print("Token IDs:", ids)
        print("Token count:", len(ids))
        print("Decoded:", decoded)

    print("\nHekmat Tokenizer integration: PASS")


if __name__ == "__main__":
    main()