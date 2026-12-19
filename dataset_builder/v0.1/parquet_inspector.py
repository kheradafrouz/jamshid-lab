from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training")

files = [
    "train_00000.parquet",
    "train_00001.parquet",
    "test_00000.parquet",
]

for filename in files:
    path = DATA_DIR / filename
    parquet = pq.ParquetFile(path)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("ROWS:", parquet.metadata.num_rows)
    print("ROW GROUPS:", parquet.num_row_groups)
    print("SCHEMA:")
    print(parquet.schema)

    print("\nSAMPLES:")
    for batch in parquet.iter_batches(batch_size=3):
        for row in batch.to_pylist():
            print(repr(row)[:1500])
        break
