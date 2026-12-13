from pathlib import Path
from hekmat_tokenizer import HekmatTokenizer, Normalization
import traceback
import time


# ==========================================
# PATH CONFIGURATION
# ==========================================

CORPUS_PATH = Path(
    r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\tokenizer_dataset\corpus.txt"
)

OUTPUT_DIR = Path(
    r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\tokenizer_dataset\models"
)

WORKERS = 0
MIN_FREQUENCY = 2

SPECIAL_TOKENS = (
    "<|endoftext|>",
)


# ==========================================
# TOKENIZER CONFIGURATIONS
# ==========================================

CONFIGS = [
    {
        "name": "gpt2_32k",
        "vocab_size": 32000,
        "persian": False,
        "pretokenizer": "gpt2",
        "normalization": Normalization.NONE,
    },
    {
        "name": "persian_32k",
        "vocab_size": 32000,
        "persian": True,
        "pretokenizer": "persian",
        "normalization": Normalization.PERSIAN_STANDARD,
    },
    {
        "name": "full_persian_32k",
        "vocab_size": 32000,
        "persian": True,
        "pretokenizer": "persian",
        "normalization": Normalization.PERSIAN_FULL,
    },
    {
        "name": "full_persian_48k",
        "vocab_size": 48000,
        "persian": True,
        "pretokenizer": "persian",
        "normalization": Normalization.PERSIAN_FULL,
    },
]


# ==========================================
# PROGRESS CALLBACK
# ==========================================

def progress_callback(current, total):
    if total > 0:
        percent = current * 100 / total
        print(
            f"\rTraining progress: {percent:.1f}% "
            f"({current}/{total})",
            end="",
            flush=True,
        )


# ==========================================
# TRAIN AND SAVE
# ==========================================

def train_tokenizer(config):

    name = config["name"]

    print("\n" + "=" * 65)
    print(f"Training: {name}")
    print("=" * 65)

    start_time = time.time()

    output_path = OUTPUT_DIR / name

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Train
    tokenizer = HekmatTokenizer.train(
        corpus_path=str(CORPUS_PATH),

        vocab_size=config["vocab_size"],

        workers=WORKERS,

        special_tokens=SPECIAL_TOKENS,

        min_frequency=MIN_FREQUENCY,

        persian=config["persian"],

        pretokenizer=config["pretokenizer"],

        normalization=config["normalization"],

        progress=progress_callback,
    )

    print("\n\nTraining completed.")

    # Verify vocabulary size
    actual_vocab = tokenizer.get_vocab_size()

    print(f"Target vocabulary: {config['vocab_size']}")
    print(f"Actual vocabulary: {actual_vocab}")

    # Save native Hekmat + Hugging Face files
    # Lossy HF export is needed for full Persian ZWNJ insertion.
    saved_files = tokenizer.save_pretrained(
        str(output_path),
        allow_lossy_hf=True,
    )

    elapsed = time.time() - start_time

    print("\nSaved files:")

    for file in saved_files:
        print(f"  {file}")

    print(f"\nOutput directory: {output_path}")
    print(f"Time elapsed: {elapsed / 60:.2f} minutes")

    return {
        "name": name,
        "vocab_size": actual_vocab,
        "output": str(output_path),
        "time": elapsed,
        "success": True,
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)
    print("HEKMAT TOKENIZER TRAINING PIPELINE")
    print("=" * 65)

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Corpus not found: {CORPUS_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for config in CONFIGS:

        try:
            result = train_tokenizer(config)
            results.append(result)

        except Exception as error:

            print("\nTRAINING FAILED!")
            print(f"Model: {config['name']}")
            print(f"Error: {error}")

            traceback.print_exc()

            results.append({
                "name": config["name"],
                "success": False,
                "error": str(error),
            })

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n\n")
    print("=" * 65)
    print("FINAL TRAINING REPORT")
    print("=" * 65)

    for result in results:

        status = (
            "SUCCESS"
            if result["success"]
            else "FAILED"
        )

        print(f"\nModel: {result['name']}")
        print(f"Status: {status}")

        if result["success"]:
            print(f"Vocabulary: {result['vocab_size']}")
            print(f"Time: {result['time'] / 60:.2f} min")
            print(f"Path: {result['output']}")

        else:
            print(f"Error: {result['error']}")

    successful = sum(
        1 for r in results if r["success"]
    )

    print("\n" + "=" * 65)
    print(f"Completed: {successful}/{len(CONFIGS)}")
    print("=" * 65)


if __name__ == "__main__":
    main()
