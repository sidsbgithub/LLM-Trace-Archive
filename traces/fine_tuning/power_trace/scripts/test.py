from pathlib import Path
import pyarrow.parquet as pq

table = pq.read_table(Path(__file__).parent.parent / "data" / "power-trace.parquet")
print(table.slice(0, 1).to_pylist())
