"""Convert the converted LLM-PowerTrace CSV to the unified fine-tuning format (see README) as parquet."""

import pandas as pd

from schema import CONVERTED, write

PRECISIONS = {"torch.bfloat16": "bf16", "torch.float32": "fp32"}  # "Not reported" -> empty

df = pd.read_csv(CONVERTED / "power_trace/power_trace.csv")
write(df, "power_trace", "power_trace", job_id=df["run_id"],
      training={
          "grad_accum_steps": df["grad_accum_steps"],
          "global_batch_size": df["global_batch_size"],
          "precision": df["compute_dtype"].map(PRECISIONS),
      },
      execution={"runtime_s": df["duration_observed_s"]},
      energy={  # totals over the run's GPUs
          "energy_wh": df["total_energy_wh"],
          "mean_power_w": df["mean_total_power_w"],
          "max_power_w": df["max_total_power_w"],
      })
