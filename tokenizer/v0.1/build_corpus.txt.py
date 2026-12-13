
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Dataset directory
ROOT = Path(__file__).parent / "tokenizer_dataset"

# Output file
OUTPUT = ROOT / "corpus.txt"

# Find all parquet files recursively
parquet_files = sorted(ROOT.rglob("*.parquet"))

total_rows = 0
total_chars = 0
failed_files = []

print(f"Found {len(parquet_files)} parquet files.")

with OUTPUT.open("w", encoding="utf-8", newline="\n") as out:

    for file in tqdm(parquet_files, desc="Building corpus"):

        try:
            # Read only the text column
            df = pd.read_parquet(file, columns=["text"])

            for text in df["text"]:
                if pd.isna(text):
                    continue

                text = str(text).strip()

                if not text:
                    continue

                out.write(text)
                out.write("\n\n")

                total_rows += 1
                total_chars += len(text)

            del df

        except Exception as e:
            failed_files.append((file, str(e)))
            print(f"\nError in {file}: {e}")

print("\n========== CORPUS REPORT ==========")
print(f"Parquet files found : {len(parquet_files)}")
print(f"Documents processed: {total_rows:,}")
print(f"Total characters   : {total_chars:,}")
print(f"Output file        : {OUTPUT}")
print(f"Failed files       : {len(failed_files)}")
print(f"Output size        : {OUTPUT.stat().st_size / (1024**3):.3f} GB")
