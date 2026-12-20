"""Convert QLoRA-Experiment logs into one CSV row per log for `kavier training --input_csv`."""

import ast
import re
import shlex
from pathlib import Path

import pandas as pd

MODEL_NAMES = {
    "huggyllama/llama-7b": "llama-7b",
    "meta-llama/Llama-2-7b-hf": "llama-7b",
    "WizardLM/WizardLM-7B-V1.0": "llama-7b",
    "meta-llama/Llama-2-70b-hf": "llama2-70b",
    "WizardLM/WizardLM-70B-V1.0": "llama2-70b",
}
METHODS = {"std": "full", "lora": "lora", "qlora": "qlora"}
GPU_NAMES = {"A100": "A100-80GB", "L40": "L40"}  # Kavier has no L40; kept as-is on purpose

FT_DIR = Path(__file__).resolve().parents[2]
LOGS = FT_DIR / "data/raw/qlora_experiment/logfiles"
OUTPUT = FT_DIR / "data/converted/qlora_experiment/qlora_experiment.csv"


def parse_args(text):
    """The finetune.py command line as {flag: value}; bare flags become True."""
    line = next(l for l in text.splitlines() if "finetune.py" in l)
    tokens = shlex.split(line.split("finetune.py", 1)[1])
    args = {}
    for i, token in enumerate(tokens):
        if token.startswith("--"):
            has_value = i + 1 < len(tokens) and not tokens[i + 1].startswith("--")
            args[token[2:]] = tokens[i + 1] if has_value else True
    return args


def last_metrics(text, first_key):
    """The last logged metrics dict that starts with first_key, e.g. {'train_runtime': ...}."""
    found = re.findall(r"\{'%s'[^}]*\}" % first_key, text)
    return ast.literal_eval(found[-1].replace("nan", "None")) if found else {}


rows = []
for log in sorted(LOGS.glob("*.log")):
    text = log.read_text(encoding="utf-8", errors="replace")
    args = parse_args(text)
    count, gpu = re.search(r"-(\d+)x(A100|L40)", log.name).groups()

    batch_size = int(args["per_device_train_batch_size"])
    tokens_per_sample = int(args["source_max_len"]) + int(args["target_max_len"])
    number_gpus = int(count)
    grad_accum_steps = int(args["gradient_accumulation_steps"])
    train = last_metrics(text, "train_runtime")
    evaluation = last_metrics(text, "eval_loss")
    mmlu = last_metrics(text, "mmlu_loss")

    row = {
        "model_name": MODEL_NAMES.get(args.get("model_name_or_path"), args.get("model_name_or_path")),
        "method": METHODS[args["method"]],
        "gpu_model": GPU_NAMES[gpu],
        "tokens_per_sample": tokens_per_sample,
        "batch_size": batch_size,
        "number_gpus": number_gpus,
        "number_nodes": 1,
        "total_tokens": int(args["max_steps"]) * grad_accum_steps * batch_size * tokens_per_sample * number_gpus,
        "grad_accum_steps": grad_accum_steps,
        # train_runtime includes evaluation time when these are true.
        "do_eval": "do_eval" in args,
        "do_mmlu_eval": "do_mmlu_eval" in args,
        # Final train metrics, then the last evaluation and MMLU results.
        "train_runtime_s": train.get("train_runtime"),
        "samples_per_s": train.get("train_samples_per_second"),
        "steps_per_s": train.get("train_steps_per_second"),
        "train_loss": train.get("train_loss"),
        "epoch": train.get("epoch"),
        "eval_loss": evaluation.get("eval_loss"),
        "eval_runtime_s": evaluation.get("eval_runtime"),
        "mmlu_loss": mmlu.get("mmlu_loss"),
        "mmlu_eval_accuracy": mmlu.get("mmlu_eval_accuracy"),
        "file": log.name,
    }
    for key, value in args.items():  # every other command-line argument, original name
        row.setdefault(key, value)
    rows.append(row)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).convert_dtypes().to_csv(OUTPUT, index=False, encoding="utf-8")
print(f"Wrote {len(rows)} rows to {OUTPUT}")
