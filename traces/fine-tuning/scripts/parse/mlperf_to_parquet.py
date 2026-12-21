"""Convert the converted MLPerf CSVs to the unified fine-tuning format (see README) as parquet, one file per round."""

import pandas as pd

from schema import CONVERTED, write

for path in sorted((CONVERTED / "mlperf").glob("*.csv")):
    df = pd.read_csv(path)
    # A run is unique within a round by its submitter, system and run number.
    job_id = df["vendor"] + "/" + df["system_dir"] + "/" + df["run"].astype(str)
    write(df, "mlperf", path.stem, job_id,
          training={
              "total_tokens": df["total_tokens"],  # empty for aborted runs
              "grad_accum_steps": df["gradient_accumulation_steps"],
              "global_batch_size": df["global_batch_size"],
          },
          execution={"runtime_s": df["time_to_train_min"] * 60})
