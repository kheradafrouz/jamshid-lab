
import argparse
import traceback
import time
from pathlib import Path

from hekmat_tokenizer import HekmatTokenizer, Normalization


# ==========================================
# PROGRESS CALLBACK
# ==========================================

def progress_callback(current, total):
    if total > 0:
        percent = current * 100 / total

        print(
            f"\rTraining progress: {percent:.1f}% "
            f"({current:,}/{total:,})",
            end="",
            flush=True,
        )


# ==========================================
# NORMALIZATION
# ==========================================

NORMALIZATIONS = {
    "none": Normalization.NONE,
    "persian": Normalization.PERSIAN_STANDARD,
    "full_persian": Normalization.PERSIAN_FULL,
}


# ==========================================
# TRAIN AND SAVE
# ==========================================

def train_tokenizer(args):

    name = args.name

    print("\n" + "=" * 65)
    print(f"Training: {name}")
    print("=" * 65)

    start_time = time.time()

    output_path = args.output / name

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalization = NORMALIZATIONS[args.normalization]

    # Train
    tokenizer = HekmatTokenizer.train(
        corpus_path=str(args.corpus),

        vocab_size=args.vocab_size,

        workers=args.workers,

        special_tokens=args.special_tokens,

        min_frequency=args.min_frequency,

        persian=args.persian,

        pretokenizer=args.pretokenizer,

        normalization=normalization,

        progress=progress_callback,
    )

    print("\n\nTraining completed.")

    # Verify vocabulary size
    actual_vocab = tokenizer.get_vocab_size()

    print(f"Target vocabulary: {args.vocab_size:,}")
    print(f"Actual vocabulary: {actual_vocab:,}")

    # Save native Hekmat + Hugging Face files
    saved_files = tokenizer.save_pretrained(
        str(output_path),
        allow_lossy_hf=args.allow_lossy_hf,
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
# ARGUMENT PARSER
# ==========================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Train a Hekmat Tokenizer from a text corpus."
    )

    # Input / Output
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Path to input corpus TXT file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory to save trained tokenizer.",
    )

    # Model configuration
    parser.add_argument(
        "--name",
        type=str,
        default="persian_32k",
        help="Tokenizer model name.",
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=8192,
        help="Target vocabulary size. Default: 8192.",
    )

    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum token frequency. Default: 2.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of training workers. Default: 0.",
    )

    # Persian settings
    parser.add_argument(
        "--persian",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable Persian processing.",
    )

    parser.add_argument(
        "--pretokenizer",
        type=str,
        default="persian",
        help="Pretokenizer configuration.",
    )

    parser.add_argument(
        "--normalization",
        type=str,
        choices=["none", "persian", "full_persian"],
        default="full_persian",
        help="Normalization: none, persian, full_persian.",
    )

    # Special tokens
    parser.add_argument(
        "--special-tokens",
        nargs="*",
        default=["<|endoftext|>"],
        help="Special tokens.",
    )

    # Hugging Face export
    parser.add_argument(
        "--allow-lossy-hf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow lossy Hugging Face export.",
    )

    return parser.parse_args()


# ==========================================
# MAIN
# ==========================================

def main():

    args = parse_args()

    print("=" * 65)
    print("HEKMAT TOKENIZER TRAINING PIPELINE")
    print("=" * 65)

    # Validate arguments
    args.corpus = args.corpus.resolve()
    args.output = args.output.resolve()

    if not args.corpus.is_file():
        raise FileNotFoundError(
            f"Corpus not found: {args.corpus}"
        )

    if args.corpus.suffix.lower() != ".txt":
        raise ValueError("Corpus must be a .txt file.")

    if args.vocab_size <= 0:
        raise ValueError("vocab-size must be greater than zero.")

    if args.min_frequency <= 0:
        raise ValueError("min-frequency must be greater than zero.")

    if args.workers < 0:
        raise ValueError("workers cannot be negative.")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"\nCorpus         : {args.corpus}")
    print(f"Output         : {args.output}")
    print(f"Model name     : {args.name}")
    print(f"Vocab size     : {args.vocab_size:,}")
    print(f"Min frequency  : {args.min_frequency}")
    print(f"Workers        : {args.workers}")
    print(f"Persian        : {args.persian}")
    print(f"Pretokenizer   : {args.pretokenizer}")
    print(f"Normalization  : {args.normalization}")
    print(f"Special tokens : {args.special_tokens}")

    # Train
    try:

        result = train_tokenizer(args)

    except Exception as error:

        print("\nTRAINING FAILED!")
        print(f"Error: {error}")

        traceback.print_exc()

        raise SystemExit(1)

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n\n")
    print("=" * 65)
    print("FINAL TRAINING REPORT")
    print("=" * 65)

    print(f"Model      : {result['name']}")
    print("Status     : SUCCESS")
    print(f"Vocabulary : {result['vocab_size']:,}")
    print(f"Time       : {result['time'] / 60:.2f} min")
    print(f"Path       : {result['output']}")

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
