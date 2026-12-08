"""Stream final_iitm_engagement_labelled_dataset.csv (3.4 GB) into a float32 Parquet cache.

Low-memory: reads ~64 MB CSV blocks with pyarrow and writes one row group per block.
Usage: python convert_to_parquet.py
"""
from pathlib import Path
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent / "data"
SRC = BASE / "final_iitm_engagement_labelled_dataset.csv"
DST = BASE / "final_iitm.parquet"

with open(SRC, "r") as f:
    cols = f.readline().strip().split(",")

types = {c: pa.float32() for c in cols}
types["pincode"] = pa.string()          # keep raw so malformed pincodes are visible
types["tarvar"] = pa.string()
types["applied_loan_id_hash"] = pa.string()

reader = pcsv.open_csv(
    SRC,
    read_options=pcsv.ReadOptions(block_size=64 << 20),
    convert_options=pcsv.ConvertOptions(
        column_types=types,
        null_values=["", "NA", "NaN", "nan", "null", "None"],
        strings_can_be_null=True,
    ),
)
writer = None
n = 0
for batch in reader:
    tbl = pa.Table.from_batches([batch])
    if writer is None:
        writer = pq.ParquetWriter(DST, tbl.schema, compression="zstd")
    writer.write_table(tbl)
    n += tbl.num_rows
    print(f"{n:,} rows", flush=True)
writer.close()
print("done ->", DST)
