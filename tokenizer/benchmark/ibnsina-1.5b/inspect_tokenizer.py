
import os
import pickle
import torch

TOKENIZER_PATH = "./tokenizer_files"

PKL_PATH = os.path.join(TOKENIZER_PATH, "tokenizer.pkl")
TOKEN_BYTES_PATH = os.path.join(TOKENIZER_PATH, "token_bytes.pt")
PARAMS_PATH = os.path.join(TOKENIZER_PATH, "params")


# =====================================
# 1. Load tokenizer.pkl
# =====================================

print("=" * 60)
print("TOKENIZER.PKL")
print("=" * 60)

if os.path.exists(PKL_PATH):

    # Only load pickle files from a trusted source.
    with open(PKL_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    print("Tokenizer type:", type(tokenizer))
    print("Tokenizer class:", tokenizer.__class__.__name__)

    print("\nAttributes:")
    print(dir(tokenizer))

    print("\nTokenizer object:")
    print(repr(tokenizer)[:3000])

    print("\nNon-callable attributes:")

    for attr in dir(tokenizer):
        if not attr.startswith("__"):
            try:
                value = getattr(tokenizer, attr)

                if not callable(value):
                    print(
                        f"{attr}: "
                        f"{type(value)} -> "
                        f"{repr(value)[:300]}"
                    )
            except Exception as e:
                print(f"{attr}: ERROR -> {e}")

else:
    print("tokenizer.pkl not found!")


# =====================================
# 2. Load token_bytes.pt
# =====================================

print("\n" + "=" * 60)
print("TOKEN_BYTES.PT")
print("=" * 60)

if os.path.exists(TOKEN_BYTES_PATH):

    token_bytes = torch.load(
        TOKEN_BYTES_PATH,
        map_location="cpu",
        weights_only=False
    )

    print("Type:", type(token_bytes))
    print("Shape:", getattr(token_bytes, "shape", None))
    print("Dtype:", getattr(token_bytes, "dtype", None))

    if isinstance(token_bytes, torch.Tensor):

        print("\nFirst 10 items:")
        print(token_bytes[:10])

        print("\nFull tensor:")
        print(token_bytes)

    elif isinstance(token_bytes, (list, tuple)):

        print("Length:", len(token_bytes))
        print("First 10 items:", token_bytes[:10])

    elif isinstance(token_bytes, dict):

        print("Keys:", list(token_bytes.keys()))

        for key, value in list(token_bytes.items())[:10]:
            print(
                f"{key}: "
                f"type={type(value)}, "
                f"value={repr(value)[:300]}"
            )

    else:
        print("Object:", repr(token_bytes)[:3000])

else:
    print("token_bytes.pt not found!")


# =====================================
# 3. Read params
# =====================================

print("\n" + "=" * 60)
print("PARAMS")
print("=" * 60)

if os.path.exists(PARAMS_PATH):

    with open(PARAMS_PATH, "rb") as f:
        params = f.read()

    print("File size:", len(params), "bytes")
    print("Raw bytes:")
    print(repr(params[:2000]))

    print("\nText representation:")

    try:
        print(params.decode("utf-8"))
    except UnicodeDecodeError:
        print("Params is not valid UTF-8 text.")

else:
    print("params file not found!")


# =====================================
# 4. Summary
# =====================================

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print("Tokenizer loaded:", "tokenizer" in globals())
print("Token bytes loaded:", "token_bytes" in globals())
print("Params loaded:", "params" in globals())

print("\nInspection completed.")
