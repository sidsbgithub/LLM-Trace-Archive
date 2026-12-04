#!/usr/bin/env python3
"""Print the first rows of a parquet file: python3 read_parquet.py <file> [-n ROWS] [-c COLUMN ...]"""
import argparse

import pandas as pd
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description="Print the first rows of a parquet file.")
    parser.add_argument("file")
    parser.add_argument("-n", "--rows", type=int, default=20, help="number of rows (default: 20)")
    parser.add_argument("-c", "--columns", nargs="+", help="only these columns (default: all)")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be at least 1")

    file = pq.ParquetFile(args.file)
    names = file.schema_arrow.names
    if unknown := set(args.columns or []) - set(names):
        parser.error(f"unknown column {', '.join(sorted(unknown))}; choose from {', '.join(names)}")

    # Reads only the first batch, so it is also fast for files with millions of rows
    batch = next(file.iter_batches(batch_size=args.rows, columns=args.columns), None)
    print(f"{args.file}: {file.metadata.num_rows:,} rows, {len(names)} columns")
    if batch is None:
        print("(no rows)")
        return
    with pd.option_context("display.max_columns", None, "display.max_rows", None, "display.width", 160, "display.max_colwidth", 40):
        print(batch.to_pandas())


if __name__ == "__main__":
    main()
