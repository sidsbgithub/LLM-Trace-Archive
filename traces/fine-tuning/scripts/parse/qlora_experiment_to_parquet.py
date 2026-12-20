"""Convert the converted QLoRA-Experiment CSV to the unified fine-tuning format (see README) as parquet."""

import numpy as np
import pandas as pd

from schema import CONVERTED, write

df = pd.read_csv(CONVERTED / "qlora_experiment/qlora_experiment.csv")
# Models without a Kavier name are Hugging Face paths: "tiiuae/falcon-7b" -> "falcon-7b".
df["model_name"] = df["model_name"].str.split("/").str[-1].str.lower()

write(df, "qlora_experiment", "qlora_experiment", job_id=df["file"].str.removesuffix(".log"),
      training={
          "total_tokens": df["total_tokens"],
          "grad_accum_steps": df["grad_accum_steps"],
          "global_batch_size": df["batch_size"] * df["grad_accum_steps"] * df["number_gpus"] * df["number_nodes"],
          # Compute dtype; QLoRA runs (bits = 4) also quantize the weights to 4 bits.
          "precision": np.select([df["bf16"] == True, df["fp16"] == True], ["bf16", "fp16"], "fp32"),
      },
      execution={
          # The trainer logs train_runtime only when training finishes; it includes evaluation if enabled.
          "state": df["train_runtime_s"].notna().map({True: "ok", False: None}),
          "runtime_s": df["train_runtime_s"],
      })
